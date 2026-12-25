use std::collections::{BTreeMap, BTreeSet};

use smallvec::smallvec;

use crate::egraph::enode::ENode;
use crate::ir::call_conv::ArgType;
use crate::ir::effectful::{EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function, StackSlotData};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;

use crate::ir::source::{Scope, ScopeId, ScopeKind};

use super::remap::RemapContext;

/// Collect all ClassIds referenced as operands by effectful ops.
fn collect_referenced_ids(ops: &[EffectfulOp]) -> BTreeSet<ClassId> {
    let mut ids = BTreeSet::new();
    for op in ops {
        match op {
            EffectfulOp::Load { .. }
            | EffectfulOp::Store { .. }
            | EffectfulOp::Sync { .. }
            | EffectfulOp::Call { .. } => {
                ids.extend(op.reads().into_iter().map(EffOperand::class));
            }
            EffectfulOp::Branch {
                cond,
                true_args,
                false_args,
                ..
            } => {
                ids.insert(cond.class());
                ids.extend(true_args.expect_classes());
                ids.extend(false_args.expect_classes());
            }
            EffectfulOp::Jump { args, .. } => {
                ids.extend(args.expect_classes());
            }
            EffectfulOp::Switch { index, .. } => {
                ids.insert(index.class());
            }
            EffectfulOp::Ret { vals, .. } => ids.extend(vals.iter().map(EffOperand::class)),
        }
    }
    ids.remove(&ClassId::NONE);
    ids
}

/// Collect ClassIds produced (defined) by effectful ops (Load results, Call results).
fn collect_produced_ids(ops: &[EffectfulOp]) -> BTreeSet<ClassId> {
    ops.iter()
        .flat_map(EffectfulOp::results)
        .map(EffOperand::class)
        .collect()
}

/// Makes the copies of memory that the call `ops[op_idx]` of `block_idx` passes, each in a
/// new stack slot whose address the call then passes as a value. Returns the call's new index.
fn make_copies(caller: &mut Function, block_idx: usize, op_idx: usize) -> usize {
    let EffectfulOp::Call {
        line,
        args,
        arg_tys,
        ..
    } = &mut caller.blocks[block_idx].ops[op_idx]
    else {
        panic!("op at [{block_idx}][{op_idx}] is not a call");
    };
    let line = *line;
    let egraph = caller.egraph.as_mut().expect("caller must have an egraph");
    let mut uid = egraph.fresh_effect_uid();
    let mut copies = Vec::new();
    for (arg, arg_ty) in args.iter_mut().zip(arg_tys) {
        let ArgType::Copy { bytes } = *arg_ty else {
            continue;
        };
        let slot = caller.stack_slots.len() as u32;
        caller.stack_slots.push(StackSlotData {
            size: bytes,
            align: 8,
        });
        let from = arg.class();
        let to = egraph.add_op(PseudoOp::StackAddr(slot), &[]);
        for word in 0..bytes / 8 {
            let mut at = |base: ClassId| {
                let offset = egraph.add_op(PureOp::Iconst(i64::from(word) * 8, Type::I64), &[]);
                EffOperand::Class(egraph.add_op(PureOp::Add, &[base, offset]))
            };
            let (load, store) = (at(from), at(to));
            let word = EffOperand::Class(egraph.add_op(PseudoOp::LoadResult(uid, Type::I64), &[]));
            uid += 1;
            copies.push(EffectfulOp::Load {
                addr: load,
                ty: Type::I64,
                result: word,
                within: None,
                line,
            });
            copies.push(EffectfulOp::Store {
                addr: store,
                val: word,
                ty: Type::I64,
                line,
            });
        }
        *arg = EffOperand::Class(to);
        *arg_ty = ArgType::Value(Type::I64);
    }
    let call = op_idx + copies.len();
    caller.blocks[block_idx].ops.splice(op_idx..op_idx, copies);
    call
}

/// Copies `callee` into the caller for the call at `ops[op_idx]` of `block_idx`: its stack
/// slots, its machine code, its scopes and its values. Returns its blocks, which are not
/// yet the caller's and still end in the callee's returns.
fn import_body(
    caller: &mut Function,
    block_idx: usize,
    op_idx: usize,
    callee: &Function,
) -> Vec<BasicBlock> {
    let call_op = &caller.blocks[block_idx].ops[op_idx];
    let call_line = call_op.line();
    let EffectfulOp::Call { args, .. } = call_op else {
        panic!("op at [{block_idx}][{op_idx}] is not a call");
    };
    // The callee's slots are numbered from the caller's count, so this comes before they
    // are appended.
    let call_arg_classes: Vec<ClassId> = args.iter().map(EffOperand::class).collect();
    let call = ScopeId(caller.source.scopes.len() as u32);
    caller.source.scopes.push(Scope {
        kind: ScopeKind::InlinedCall {
            callee: callee.name.clone(),
            header: callee.source.header,
        },
        at: call_line,
    });
    let mut remap = RemapContext::new(caller, callee, &call_arg_classes, Some(call));
    caller.source.scopes.extend(remap.remap_scopes(callee));
    let variables = remap.remap_variables(callee);
    caller.source.variables.extend(variables);

    caller.stack_slots.extend_from_slice(&callee.stack_slots);
    caller.machine_code.extend_from_slice(&callee.machine_code);

    let caller_egraph = caller.egraph.as_mut().expect("caller must have an egraph");
    let callee_egraph = callee.egraph.as_ref().expect("callee must have an egraph");
    remap.import_egraph(caller_egraph, callee_egraph);
    remap.remap_blocks(callee)
}

/// Inlines the call `block_idx` ends with, right before a return of its result. The
/// callee's returns are then the caller's, so a tail call in the callee is one here.
pub fn inline_tail_call(caller: &mut Function, block_idx: usize, callee: &Function) {
    let call = make_copies(caller, block_idx, caller.blocks[block_idx].ops.len() - 2);
    let body = import_body(caller, block_idx, call, callee);
    let ops = &mut caller.blocks[block_idx].ops;
    ops.truncate(call);
    ops.push(EffectfulOp::Jump {
        target: body[0].id,
        args: TermArgs::default(),
    });
    let last = body.iter().map(|b| b.id).max().unwrap_or(0);
    caller.next_block_id = caller.next_block_id.max(last + 1);
    caller.blocks.extend(body);
}

/// Inline a single call site in the caller function.
///
/// `block_idx` and `op_idx` identify the Call op within the caller's blocks.
/// `callee` is a cloned copy of the function being inlined.
pub fn inline_call_site(caller: &mut Function, block_idx: usize, op_idx: usize, callee: &Function) {
    let op_idx = make_copies(caller, block_idx, op_idx);
    // Extract the Call op details.
    let call_op = &caller.blocks[block_idx].ops[op_idx];
    let (call_args, ret_tys, call_results) = match call_op {
        EffectfulOp::Call {
            args,
            ret_tys,
            results,
            ..
        } => (args.clone(), ret_tys.clone(), results.clone()),
        _ => panic!("inline_call_site: op at [{block_idx}][{op_idx}] is not a Call"),
    };

    let mut remapped_blocks = import_body(caller, block_idx, op_idx, callee);
    // Behind them comes the rest of the caller now, and not a return.
    for op in remapped_blocks.iter_mut().flat_map(|b| &mut b.ops) {
        if let EffectfulOp::Call { must_tail, .. } = op {
            *must_tail = false;
        }
    }

    // Determine the callee entry block (first block after remapping).
    let callee_entry_id = remapped_blocks[0].id;

    // Create continuation block ID.
    let max_existing = caller.blocks.iter().map(|b| b.id).max().unwrap_or(0);
    let max_remapped = remapped_blocks.iter().map(|b| b.id).max().unwrap_or(0);
    let cont_id = max_existing.max(max_remapped) + 1;

    // Split caller block at call site.
    let original_ops = &caller.blocks[block_idx].ops;
    let ops_before: Vec<_> = original_ops[..op_idx].to_vec();
    let ops_after: Vec<_> = original_ops[op_idx + 1..].to_vec();

    // Find ClassIds referenced in ops_after that need to survive across inlined blocks.
    // These are values available before the call but used after it, excluding call results
    // (which get their own block params via the return value mechanism).
    let referenced_in_after = collect_referenced_ids(&ops_after);
    let produced_in_after = collect_produced_ids(&ops_after);
    let available_before: BTreeSet<ClassId> = {
        let mut avail = BTreeSet::new();
        // Caller function params dominate every block and are always available.
        avail.extend(caller.param_class_ids.iter().copied());
        avail.extend(collect_referenced_ids(&ops_before));
        avail.extend(collect_produced_ids(&ops_before));
        avail.extend(call_args.iter().map(EffOperand::class));
        avail.extend(call_results.iter().map(EffOperand::class));
        avail
    };

    let call_result_set: BTreeSet<ClassId> = call_results.iter().map(EffOperand::class).collect();
    let external_ids: Vec<ClassId> = referenced_in_after
        .difference(&produced_in_after)
        .filter(|id| available_before.contains(id) && !call_result_set.contains(id))
        .copied()
        .collect();

    // Build continuation block param types: returned values + external live-through values.
    let mut cont_param_types = ret_tys.clone();
    let caller_egraph = caller.egraph.as_ref().expect("caller must have egraph");
    for &id in &external_ids {
        let canonical = caller_egraph.unionfind.find_immutable(id);
        let ty = caller_egraph.classes[canonical.0 as usize].ty.clone();
        cont_param_types.push(ty);
    }

    let mut cont_block = BasicBlock::new(cont_id, cont_param_types);

    // Create BlockParam e-nodes for external params and build substitution map.
    let caller_egraph = caller.egraph.as_mut().expect("caller must have egraph");
    let ret_param_count = ret_tys.len();
    let mut subst_map: BTreeMap<ClassId, ClassId> = BTreeMap::new();

    for (i, &ext_id) in external_ids.iter().enumerate() {
        let param_idx = (ret_param_count + i) as u32;
        let canonical = caller_egraph.find(ext_id);
        let ty = caller_egraph.classes[canonical.0 as usize].ty.clone();
        let bp_enode = ENode {
            op: Op::Pure(PureOp::BlockParam(cont_id, param_idx, ty)),
            children: smallvec![],
        };
        let bp_class = caller_egraph.add(bp_enode);
        subst_map.insert(ext_id, bp_class);
    }

    // Substitute external ClassIds in ops_after with their BlockParam equivalents.
    let substituted_ops: Vec<EffectfulOp> = ops_after
        .iter()
        .map(|op| {
            let mut op = op.clone();
            op.for_each_class_id_mut(|id| *id = subst_map.get(id).copied().unwrap_or(*id));
            op
        })
        .collect();
    cont_block.ops = substituted_ops;

    // Original block: ops before + jump to callee entry.
    caller.blocks[block_idx].ops = ops_before;
    caller.blocks[block_idx].ops.push(EffectfulOp::Jump {
        target: callee_entry_id,
        args: TermArgs::default(),
    });

    // Rewrite callee Ret ops to Jump to continuation block,
    // passing the returned values + external live-through values.
    for block in &mut remapped_blocks {
        if let Some(op) = block.ops.last_mut()
            && let EffectfulOp::Ret { vals, .. } = op
        {
            let returned = vals.iter().map(EffOperand::class);
            let args = TermArgs::classes(returned.chain(external_ids.iter().copied()));
            *op = EffectfulOp::Jump {
                target: cont_id,
                args,
            };
        }
    }

    // The continuation's first parameters take the places of the call's results. The
    // placeholders name a call that is gone, and left in a class one could be extracted.
    let caller_egraph = caller.egraph.as_mut().expect("caller must have egraph");
    for (index, (ty, result)) in (0u32..).zip(ret_tys.iter().zip(&call_results)) {
        let param = caller_egraph.add_op(PureOp::BlockParam(cont_id, index, ty.clone()), &[]);
        let result = caller_egraph.find(result.class());
        let placeholder = caller_egraph
            .class(result)
            .nodes
            .iter()
            .map(|node| &node.op)
            .find(|op| op.is_call_result())
            .cloned()
            .expect("the class of a call's result holds its placeholder");
        caller_egraph.merge(result, param);
        caller_egraph.remove_result_placeholder(&placeholder);
        caller_egraph.rebuild();
    }

    // Append remapped blocks and continuation block to caller.
    caller.blocks.extend(remapped_blocks);
    caller.blocks.push(cont_block);

    // Update next_block_id so fresh_block_id() won't collide with any existing block.
    caller.next_block_id = caller.next_block_id.max(cont_id + 1);
}
