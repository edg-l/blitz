//! Loop strength reduction: an address recomputed from the induction variable
//! becomes a pointer the loop already carries.
//!
//! A subscript compiles to `base + sext(index) * scale`, and every part of it
//! is re-evaluated each iteration even though only the index moved. Over the
//! innermost loop bodies of the 24 `live` kernels that is 204 of 1784
//! instructions: frame-address `lea`s, index sign-extensions, and the multiply
//! that scales the subscript.
//!
//! **Hoisting is the wrong tool and has been measured losing three times.** The
//! invariant part of `base + (i*n + k)*4` is a value that would then be live
//! across the whole body, and the loop that recomputes the most is the loop with
//! the fewest registers to spare. Strength reduction is structurally different:
//! the address becomes a header parameter stepped by a constant on the back
//! edge, so it replaces a value the loop already carries -- the induction
//! variable's own recurrence -- rather than adding one.
//!
//! # What it recognizes
//!
//! A header parameter that every back edge passes back as `param + c` is an
//! induction variable with step `c`. An address is *affine* in it when the
//! per-iteration change of the whole expression is a compile-time constant --
//! [`affine_step`] is that analysis, and it walks `add`/`sub`/`mul` by a
//! constant/`shl` by a constant/`sext`, treating every loop-invariant class as
//! step 0. A runtime-invariant step (`b[k*n + j]`, which advances by `n*4`) is
//! not reduced: the increment would be a register the loop does not otherwise
//! need.
//!
//! # It is off at every level, and what it costs to turn on
//!
//! Correct, and it loses on every row it changes: `+8.1%` instructions and
//! `+10.6%` bytes over the five programs it touched, with `struct_walk` at
//! `+26.1%` and its reloads at `2 -> 9`. Two things have to land before it pays,
//! and neither is inside this pass:
//!
//! 1. **The induction variable survives**, because the loop's bound is still
//!    tested against it, so the pointer is strictly additional rather than a
//!    replacement. Linear function test replacement -- comparing the pointer
//!    against a limit computed in the preheader -- is what makes the argument
//!    above true, and until it exists the loop carries both.
//! 2. **The pointer's increment extracts as `lea` and a copy**, not `add r, 4`:
//!    `PureOp::Addr` is priced at 0 on the assumption that a load or store folds
//!    it, which is false for a value the loop carries in a register. Pricing it
//!    honestly makes extraction prefer the two-address `add` everywhere else,
//!    where it costs a copy the cost model cannot see -- so that fix needs a
//!    two-address model, not a different number.
//!
//! `BLITZ_PASSES=+lsr` turns it on.
//!
//! # Why the sign extension is safe to step through
//!
//! `sext(idx + 1)` is `sext(idx) + 1` for every `idx` except `i32::MAX`, where
//! the recurrence and the recomputation part company. They part company on an
//! address: at that point the recomputed one is `base - 8GB`, which is outside
//! every object a program can have addressed from `base`, so a program that can
//! tell the two apart has already read or written out of bounds. This is the
//! only assumption the pass makes, and it is about the *address*, not about the
//! index arithmetic in general.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use super::indvar::{
    InductionVar, affine_step, entry_values, header_edges, induction_vars, is_invariant,
    rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

/// Run loop strength reduction over every natural loop, innermost first.
pub fn run_lsr(func: &mut Function, egraph: &mut EGraph) {
    let loops = detect_loops(func);
    if loops.is_empty() {
        return;
    }

    let trace = crate::trace::is_enabled("lsr") && crate::trace::fn_matches(&func.name);
    let mut reduced = 0usize;

    // Innermost first: `detect_loops` orders headers by RPO position, so a
    // nested loop's header follows the one that contains it.
    for loop_info in loops.iter().rev() {
        reduced += reduce_loop(func, egraph, loop_info, trace);
    }

    if trace {
        eprintln!("[lsr] fn={}: {reduced} address(es) reduced", func.name);
    }
}

/// Reduce one loop, returning how many addresses it turned into pointers.
fn reduce_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    trace: bool,
) -> usize {
    // The entry block has no predecessor outside the loop, so there is nowhere
    // to evaluate an address at the loop's entry value.
    if loop_info.header_idx == 0 {
        return 0;
    }

    let block_params = egraph.block_param_classes();
    let loop_defined = collect_loop_defined_classes(func, egraph, &loop_info.body, &block_params);
    let mut invariant_cache: HashMap<ClassId, bool> = HashMap::new();

    let ivs = induction_vars(func, egraph, loop_info, &block_params);
    if ivs.is_empty() {
        return 0;
    }

    let param_steps: BTreeMap<ClassId, i64> = ivs.iter().map(|iv| (iv.class, iv.step)).collect();
    let candidates = affine_addresses(
        func,
        egraph,
        loop_info,
        &ivs,
        &param_steps,
        &loop_defined,
        &mut invariant_cache,
    );
    if candidates.is_empty() {
        return 0;
    }

    // A pointer is live across the whole body, exactly as the induction variable
    // it steps beside is. The budget is the same one LICM hoists under: what the
    // body does not already need.
    let (gpr_demand, _) = super::pressure::concurrent_demand(
        func,
        egraph,
        loop_info.body.iter().copied(),
        &func.blocks[loop_info.header_idx].param_types,
    );
    let (gpr_budget, _) = super::pressure::budgets();
    let room = gpr_budget.saturating_sub(gpr_demand) as usize;
    if trace {
        eprintln!(
            "[lsr]   loop header={} candidates={} demand={gpr_demand} room={room}",
            loop_info.header_idx,
            candidates.len()
        );
    }
    if room == 0 {
        return 0;
    }
    let mut room = room;

    let edges = match header_edges(func, egraph, loop_info) {
        Some(edges) => edges,
        None => return 0,
    };

    let mut reduced = 0usize;
    for (addr, step) in candidates {
        if room == 0 {
            break;
        }
        let saved = recomputed_classes(
            egraph,
            addr,
            &param_steps,
            &loop_defined,
            &mut invariant_cache,
        );
        let Some(entry) = entry_values(func, egraph, loop_info, &edges) else {
            continue;
        };
        let Some(entry_value) = rebuild_at_entry(egraph, addr, &entry, &mut HashMap::new()) else {
            continue;
        };

        let header_id = func.blocks[loop_info.header_idx].id;
        let param_idx = func.blocks[loop_info.header_idx].param_types.len() as u32;
        func.blocks[loop_info.header_idx]
            .param_types
            .push(Type::I64);
        let pointer = egraph.add(ENode {
            op: Op::Pure(PureOp::BlockParam(header_id, param_idx, Type::I64)),
            children: smallvec![],
        });

        let stepped = egraph.add(ENode {
            op: Op::Pure(PureOp::Iconst(step, Type::I64)),
            children: smallvec![],
        });
        let next = egraph.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![pointer, stepped],
        });

        push_header_arg(func, edges.preheader_idx, header_id, entry_value);
        for &latch_idx in &edges.latch_indices {
            push_header_arg(func, latch_idx, header_id, next);
        }

        for &block_idx in &loop_info.body {
            for op in &mut func.blocks[block_idx].ops {
                let operand = match op {
                    EffectfulOp::Load { addr: a, .. } | EffectfulOp::Store { addr: a, .. } => a,
                    _ => continue,
                };
                if *operand == EffOperand::Class(addr) {
                    *operand = EffOperand::Class(pointer);
                }
            }
        }

        if trace {
            eprintln!("[lsr]     {addr:?} -> param {param_idx} stepping by {step}, saves {saved}");
        }
        room = room.saturating_sub(1);
        reduced += 1;
    }

    reduced
}

/// Append `arg` to whichever of `pred`'s successor argument lists targets
/// `header_id`.
fn push_header_arg(func: &mut Function, pred_idx: usize, header_id: BlockId, arg: ClassId) {
    let Some(term) = func.blocks[pred_idx].ops.last_mut() else {
        return;
    };
    match term {
        EffectfulOp::Jump { target, args } if *target == header_id => {
            args.expect_classes_mut().push(arg);
        }
        EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => {
            if *bb_true == header_id {
                true_args.expect_classes_mut().push(arg);
            }
            if *bb_false == header_id {
                false_args.expect_classes_mut().push(arg);
            }
        }
        _ => {}
    }
}

/// The addresses of loads and stores in the loop body that advance by a
/// constant, largest step first so the widest stride is reduced when the budget
/// is short.
///
/// Returns each address with its per-iteration step in bytes.
fn affine_addresses(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    ivs: &[InductionVar],
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
) -> Vec<(ClassId, i64)> {
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    let mut out: Vec<(ClassId, i64)> = Vec::new();

    for &block_idx in &loop_info.body {
        for op in &func.blocks[block_idx].ops {
            let addr = match op {
                EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } => addr.class(),
                _ => continue,
            };
            let addr = egraph.unionfind.find_immutable(addr);
            if !seen.insert(addr) {
                continue;
            }
            // An address x86-64 already encodes costs nothing to recompute, so
            // reducing it trades a free expression for a live register.
            if is_addressing_mode(
                egraph,
                addr,
                ivs,
                param_steps,
                loop_defined,
                invariant_cache,
            ) {
                continue;
            }
            for iv in ivs {
                if iv.step == 0 {
                    continue;
                }
                let mut step_cache: HashMap<ClassId, Option<i64>> = HashMap::new();
                let step = affine_step(
                    egraph,
                    addr,
                    iv,
                    param_steps,
                    loop_defined,
                    invariant_cache,
                    &mut step_cache,
                    0,
                );
                if let Some(step) = step
                    && step != 0
                {
                    out.push((addr, step));
                    break;
                }
            }
        }
    }

    out.sort_by_key(|&(cid, step)| (std::cmp::Reverse(step.abs()), cid.0));
    out
}

/// How many classes the loop body recomputes to build `c`, not counting the
/// induction variable it is built from.
///
/// This is what the reduction removes, and it is the count that says whether a
/// pointer is worth a register on a loop that has none spare.
fn recomputed_classes(
    egraph: &EGraph,
    c: ClassId,
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
) -> usize {
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    let mut stack = vec![c];
    while let Some(cid) = stack.pop() {
        let cid = egraph.unionfind.find_immutable(cid);
        if cid == ClassId::NONE || !seen.insert(cid) {
            continue;
        }
        if is_invariant(egraph, cid, param_steps, loop_defined, invariant_cache) {
            seen.remove(&cid);
            continue;
        }
        let Some(node) = single_node(egraph, cid) else {
            continue;
        };
        // A block parameter is the recurrence itself, not something rebuilt
        // from it.
        if matches!(node.op, Op::Pure(PureOp::BlockParam(..))) {
            seen.remove(&cid);
            continue;
        }
        stack.extend(node.children.iter().copied());
    }
    seen.len()
}

/// Whether `c` is `base + iv * scale`, which one `[base + index*scale]` encodes.
///
/// **This is what makes strength reduction on x86-64 a much narrower win than
/// the textbook describes.** A scaled index is part of every load and store's
/// encoding, so a subscript whose index is the induction variable itself costs
/// one sign extension and nothing else, and a pointer that replaces it costs a
/// register for the whole loop. What is left to win is the subscript the
/// addressing mode cannot hold: `a[i*n + k]`, where the multiply, the add and
/// the sign extension are all real instructions.
fn is_addressing_mode(
    egraph: &EGraph,
    c: ClassId,
    ivs: &[InductionVar],
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
) -> bool {
    let Some(node) = single_node(egraph, c) else {
        return false;
    };
    if !matches!(node.op, Op::Pure(PureOp::Add)) {
        return false;
    }
    let (a, b) = (
        egraph.unionfind.find_immutable(node.children[0]),
        egraph.unionfind.find_immutable(node.children[1]),
    );
    let index = if is_invariant(egraph, a, param_steps, loop_defined, invariant_cache) {
        b
    } else if is_invariant(egraph, b, param_steps, loop_defined, invariant_cache) {
        a
    } else {
        return false;
    };

    // Peel the scale, which the encoding holds, then the sign extension, which
    // is the one instruction this shape costs.
    let mut index = index;
    if let Some(node) = single_node(egraph, index) {
        let scaled = match node.op {
            Op::Pure(PureOp::Mul) => {
                let k = egraph
                    .get_constant(node.children[0])
                    .or_else(|| egraph.get_constant(node.children[1]));
                k.filter(|&(k, _)| matches!(k, 1 | 2 | 4 | 8)).map(|_| {
                    if egraph.get_constant(node.children[0]).is_some() {
                        node.children[1]
                    } else {
                        node.children[0]
                    }
                })
            }
            Op::Pure(PureOp::Shl) => egraph
                .get_constant(node.children[1])
                .filter(|&(n, _)| (0..=3).contains(&n))
                .map(|_| node.children[0]),
            _ => None,
        };
        if let Some(inner) = scaled {
            index = egraph.unionfind.find_immutable(inner);
        }
    }
    if let Some(node) = single_node(egraph, index)
        && matches!(node.op, Op::Pure(PureOp::Sext(_)))
    {
        index = egraph.unionfind.find_immutable(node.children[0]);
    }

    ivs.iter().any(|iv| iv.step != 0 && iv.class == index)
}
