//! Loop-carried store-to-load forwarding: a load of what the previous
//! iteration stored takes the stored value from a register instead.
//!
//! `grid[i] = (grid[i] + grid[i - 1] + carry) & 1023` reads, at `i`, the value
//! it wrote at `i - 1`. Through memory that is a store-to-load forward on every
//! iteration's dependence chain, about five cycles on Zen 3 before the add can
//! start; `gcc` keeps the stored value in a register (its predictive
//! commoning), and on `nested_carried` that is 147M cycles against 89M.
//!
//! The rewrite carries the stored value as a new header parameter: the back
//! edges pass the store's value, the preheader passes one load of the first
//! iteration's location, and the load in the body is the parameter.
//!
//! # When it holds
//!
//! - **The load's address is the store's, one iteration back.** Both are linear
//!   in one counter over loop-invariant leaves ([`loop_linear_form`]), with the
//!   same leaves and the load's constant short by exactly the store's step.
//! - **The store runs on every iteration**: its block dominates every back
//!   edge. A conditional store leaves the location holding an older value.
//! - **Nothing else in the loop writes the location**: no call, and no other
//!   store that `AliasInfo::may_alias` the load. The store itself writes the
//!   current iteration's address, never the one being read.
//! - **The first iteration's load can run in the preheader**, where it runs
//!   even when the loop does not. That is proved, not assumed: the address on
//!   entry must evaluate to a constant offset inside one stack slot.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::ir::effectful::{EffOperand, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

use super::alias::AliasInfo;
use super::cfg::{compute_idom, compute_rpo, dominates};
use super::indvar::{
    Linear, entry_values, header_edges, induction_vars, linear_form, loop_linear_form,
    push_header_arg, rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

/// Carry every value a loop stores and reads back one iteration later.
/// Returns whether anything changed.
pub(super) fn run_carry(func: &mut Function, egraph: &mut EGraph) -> bool {
    let trace = crate::trace::enabled_for("carry", &func.name);
    let mut changed = false;
    // Innermost first, as `detect_loops` orders headers outermost first.
    let loops = detect_loops(func);
    let mut idom = Vec::new();
    for loop_info in loops.iter().rev() {
        // Only a preheader put in front of a loop adds a block.
        if idom.len() != func.blocks.len() {
            idom = compute_idom(func, &compute_rpo(func));
        }
        match carry_loop(func, egraph, loop_info, &idom, trace) {
            Ok(n) => {
                changed |= n > 0;
                if trace {
                    eprintln!(
                        "[carry] fn={} header={}: {n} load(s) carried",
                        func.name, loop_info.header_idx
                    );
                }
            }
            Err(why) if trace => eprintln!(
                "[carry] fn={} header={}: {why}",
                func.name, loop_info.header_idx
            ),
            Err(_) => {}
        }
    }
    changed
}

/// A load or store of the loop body: where it is and what it names.
#[derive(Clone)]
struct Access {
    block: usize,
    op: usize,
    addr: ClassId,
    /// The stored value, or the load's result.
    value: ClassId,
    ty: Type,
    line: Line,
}

/// Returns the loads and stores of the loop, or why it is not one to look at.
fn accesses(
    func: &Function,
    loop_info: &LoopInfo,
) -> Result<(Vec<Access>, Vec<Access>), &'static str> {
    let mut loads: Vec<Access> = Vec::new();
    let mut stores: Vec<Access> = Vec::new();
    for &block in &loop_info.body {
        for (op, effect) in func.blocks[block].ops.iter().enumerate() {
            match effect {
                EffectfulOp::Load {
                    addr, result, ty, ..
                } => loads.push(Access {
                    block,
                    op,
                    addr: addr.class(),
                    value: result.class(),
                    ty: ty.clone(),
                    line: effect.line(),
                }),
                EffectfulOp::Store { addr, val, ty, .. } => stores.push(Access {
                    block,
                    op,
                    addr: addr.class(),
                    value: val.class(),
                    ty: ty.clone(),
                    line: effect.line(),
                }),
                EffectfulOp::Call { .. } => return Err("a call may write any memory"),
                EffectfulOp::Sync { .. } => {
                    return Err("a volatile or atomic access orders the others");
                }
                _ => {}
            }
        }
    }
    Ok((loads, stores))
}

/// Pairs each load with the store whose previous iteration it reads, when no
/// other store can have written those bytes in between.
fn pairs_of(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    loop_defined: &BTreeSet<ClassId>,
    loads: &[Access],
    stores: &[Access],
    idom: &[Option<usize>],
) -> Vec<(Access, Access)> {
    let ivs = induction_vars(func, egraph, loop_info);
    let param_steps: BTreeMap<ClassId, i64> = ivs.iter().map(|iv| (iv.class, iv.step)).collect();
    let alias = AliasInfo::new();
    let mut invariant_cache: HashMap<ClassId, bool> = HashMap::new();

    let every_iteration = |s: &Access| {
        loop_info
            .latches
            .iter()
            .all(|&latch| dominates(s.block, latch, idom))
    };

    let mut pairs: Vec<(Access, Access)> = Vec::new();
    for load in loads {
        let paired = ivs.iter().filter(|iv| iv.step != 0).find_map(|iv| {
            let mut form = |c: ClassId| {
                loop_linear_form(
                    egraph,
                    c,
                    iv,
                    &param_steps,
                    loop_defined,
                    &mut invariant_cache,
                )
            };
            let read = form(load.addr)?;
            stores.iter().find_map(|store| {
                if store.ty != load.ty || !every_iteration(store) {
                    return None;
                }
                let written = form(store.addr)?;
                let per_iteration = written.coefficient(iv.class).checked_mul(iv.step)?;
                let one_back = written.constant.checked_sub(per_iteration)?;
                let reads_previous =
                    per_iteration != 0 && read.terms == written.terms && read.constant == one_back;
                let others_clear = stores.iter().all(|other| {
                    (other.block, other.op) == (store.block, store.op)
                        || !alias.may_alias(other.addr, load.addr, egraph)
                });
                (reads_previous && others_clear).then(|| store.clone())
            })
        });
        if let Some(store) = paired {
            pairs.push((load.clone(), store));
        }
    }
    pairs
}

fn carry_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    idom: &[Option<usize>],
    trace: bool,
) -> Result<usize, &'static str> {
    if loop_info.header_idx == 0 {
        return Err("the entry block has no preheader to seed from");
    }

    let (loads, stores) = accesses(func, loop_info)?;
    if loads.is_empty() || stores.is_empty() {
        return Err("no load and store to pair");
    }

    let loop_defined = collect_loop_defined_classes(func, egraph, &loop_info.body);
    let pairs = pairs_of(
        func,
        egraph,
        loop_info,
        &loop_defined,
        &loads,
        &stores,
        idom,
    );
    if pairs.is_empty() {
        return Err("no load reads what the previous iteration stored");
    }

    let edges = header_edges(func, egraph, loop_info).ok_or("no single preheader")?;
    let entry = entry_values(func, egraph, loop_info, &edges).ok_or("no entry values")?;
    let header_id = func.blocks[loop_info.header_idx].id;

    let mut removed: Vec<(usize, usize)> = Vec::new();
    for (load, store) in pairs {
        let Some(seed_addr) = rebuild_at_entry(
            egraph,
            load.addr,
            &entry,
            &loop_defined,
            &mut HashMap::new(),
        ) else {
            if trace {
                eprintln!(
                    "[carry]   {:?} kept: its address is not computable on entry",
                    load.addr
                );
            }
            continue;
        };
        if !inside_one_slot(func, egraph, seed_addr, &load.ty) {
            if trace {
                eprintln!(
                    "[carry]   {:?} kept: the first iteration's address {seed_addr:?} is not \
                     provably inside one stack slot",
                    load.addr
                );
            }
            continue;
        }

        // The first iteration's value, read where the loop is entered.
        let uid = egraph.fresh_effect_uid();
        let seed = egraph.add_op(PseudoOp::LoadResult(uid, load.ty.clone()), &[]);
        let preheader = &mut func.blocks[edges.preheader_idx].ops;
        let at = preheader.len() - 1;
        preheader.insert(
            at,
            EffectfulOp::Load {
                addr: EffOperand::Class(seed_addr),
                ty: load.ty.clone(),
                result: EffOperand::Class(seed),
                within: None,
                line: load.line,
            },
        );

        let param_idx = func.blocks[loop_info.header_idx].param_types.len() as u32;
        func.blocks[loop_info.header_idx]
            .param_types
            .push(load.ty.clone());
        let carried = egraph.add_op(
            PureOp::BlockParam(header_id, param_idx, load.ty.clone()),
            &[],
        );
        push_header_arg(func, edges.preheader_idx, header_id, seed);
        for &latch in &edges.latch_indices {
            push_header_arg(func, latch, header_id, store.value);
        }

        // The load is the parameter now; its placeholder has no producer left.
        let placeholder = egraph
            .class(egraph.unionfind.find_immutable(load.value))
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Pseudo(PseudoOp::LoadResult(..))))
            .map(|n| n.op.clone());
        egraph.merge(load.value, carried);
        egraph.rebuild();
        if let Some(op) = placeholder {
            egraph.remove_result_placeholder(&op);
        }
        removed.push((load.block, load.op));
    }

    // Highest index first, so each removal leaves the others' indices valid.
    removed.sort_unstable_by(|a, b| b.cmp(a));
    for &(block, op) in &removed {
        func.blocks[block].ops.remove(op);
    }
    Ok(removed.len())
}

/// Whether `addr` is a constant offset into one stack slot, with a `ty`-wide
/// access there inside the slot: an access that reads mapped memory however
/// many times the loop runs.
fn inside_one_slot(func: &Function, egraph: &EGraph, addr: ClassId, ty: &Type) -> bool {
    let slot_of = |c: ClassId| match single_node(egraph, c).map(|n| &n.op) {
        Some(Op::Pseudo(PseudoOp::StackAddr(n))) => Some(*n),
        _ => None,
    };
    let Some(form) = linear_form(egraph, addr, &mut |leaf| {
        slot_of(leaf).map(|_| Linear::leaf(leaf))
    }) else {
        return false;
    };
    // Exactly one slot, counted once: `stack + 8`, not `2*stack` or nothing.
    let mut terms = form.terms.iter();
    let (Some((&leaf, 1)), None) = (terms.next(), terms.next()) else {
        return false;
    };
    let (Some(data), Some(width)) = (
        slot_of(leaf).and_then(|n| func.stack_slots.get(n as usize)),
        ty.byte_size(),
    ) else {
        return false;
    };
    (0..=i64::from(data.size) - width as i64).contains(&form.constant)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;

    #[test]
    fn an_access_is_inside_its_slot_only_with_its_last_byte() {
        for (offset, inside) in [
            (0, true),
            (12, true),
            (13, false),
            (-1, false),
            (i64::MAX, false),
        ] {
            let mut b = FunctionBuilder::new("f", &[], &[]);
            let slot = b.create_stack_slot(16, 8);
            let (base, offset_value) = (b.stack_addr(slot), b.iconst(offset, Type::I64));
            let addr = b.add(base, offset_value);
            b.ret(None);
            let mut func = b.finalize().expect("finalize");
            let egraph = func
                .egraph
                .take()
                .expect("a built function has its e-graph");
            let answer = inside_one_slot(&func, &egraph, addr.0, &Type::I32);
            assert_eq!(answer, inside, "offset {offset}");
        }
    }
}
