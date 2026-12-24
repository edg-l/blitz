//! Linear function test replacement: a loop's exit test moved onto a pointer.
//!
//! A loop whose counter only feeds addresses carries it for the exit test alone
//! once those addresses are pointers: `inc ecx; cmp ecx, 0x20` beside two
//! stepped pointers in `transpose`. The pointer is `addr(i)`, an affine
//! function of the counter with a non-zero coefficient, so `cc(i, bound)` holds
//! exactly when the matching unsigned order holds of `addr(i)` and
//! `addr(bound)` -- reversed when the coefficient is negative -- as long as no
//! address between the two wraps. The loop addressing them all is no argument
//! for that: it may run no iteration, or leave early. [`safe_bound`] is where
//! it is made true.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::LoopFacts;
use crate::compile::cfg::keep_block_params;
use crate::compile::indvar::{
    InductionVar, entry_values, largest_value, rebuild_at_entry, single_node,
};
use crate::compile::licm::ExtraRoots;
use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};

/// A loop's exit test as a comparison of a pointer, worked out and not yet applied.
pub(super) struct ExitTest {
    /// The address at the loop's bound, computed where the loop is entered.
    limit: ClassId,
    cc: CondCode,
    /// The counter's place among the header's parameters.
    counter_idx: usize,
}

/// Works out the test of an address that is `addr` in the counter and moves `step`
/// bytes a round, as if the loads and stores at `carried` no longer read the counter.
///
/// Refused, with the reason, when the test is not `icmp` of the counter against
/// a loop-invariant bound, when another counter steps in the loop (the pointer
/// would then not be a function of this counter alone), or when anything but the
/// test and the counter's own increment reads it: then it is still
/// carried, and moving the test only adds a register for the limit.
pub(super) fn plan(
    func: &Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    (addr, step): (ClassId, i64),
    carried: &BTreeSet<ClassId>,
    extra_roots: &ExtraRoots,
) -> Result<ExitTest, &'static str> {
    let LoopFacts {
        info: loop_info,
        edges,
        ivs,
        loop_defined,
        ..
    } = facts;
    let header_idx = loop_info.header_idx;

    let Some(EffectfulOp::Branch { cond, cc, .. }) = func.blocks[header_idx].ops.last() else {
        return Err("the header does not end in a branch");
    };
    let (cond, branch_cc) = (cond.class(), *cc);
    let Some(test) = single_node(egraph, cond) else {
        return Err("the condition is not one comparison");
    };
    let (Op::Pure(PureOp::Icmp(_)), [a, b]) = (&test.op, test.children.as_slice()) else {
        return Err("the condition is not an icmp");
    };
    let (a, b) = (
        egraph.unionfind.find_immutable(*a),
        egraph.unionfind.find_immutable(*b),
    );

    let stepping: Vec<&InductionVar> = ivs.iter().filter(|iv| iv.step != 0).collect();
    let [iv] = stepping.as_slice() else {
        return Err("not exactly one counter steps in the loop");
    };
    // The branch's code orders the comparison's operands as written.
    let (bound, index_cc) = if a == iv.class {
        (b, branch_cc)
    } else if b == iv.class {
        (a, branch_cc.swapped().ok_or("a parity or float condition")?)
    } else {
        return Err("the condition does not compare the counter");
    };
    // The index's signed order is the pointer's unsigned one, reversed when the
    // pointer runs against the index (its step and the index's differ in sign).
    let order = match index_cc {
        CondCode::Eq | CondCode::Ne => index_cc,
        CondCode::Slt => CondCode::Ult,
        CondCode::Sle => CondCode::Ule,
        CondCode::Sgt => CondCode::Ugt,
        CondCode::Sge => CondCode::Uge,
        _ => return Err("an unsigned or float comparison of the counter"),
    };
    let pointer_cc = if (step > 0) == (iv.step > 0) {
        order
    } else {
        order.swapped().expect("an integer order")
    };

    if index_is_read_elsewhere(func, egraph, facts, iv, carried, extra_roots) {
        return Err("the counter is read by more than its test and its increment");
    }

    // The limit: the address at the bound, computed where the loop is entered.
    let mut entry = entry_values(func, egraph, loop_info, edges)
        .ok_or("the preheader does not jump to the header")?;
    let bound_on_entry = rebuild_at_entry(egraph, bound, &entry, loop_defined, &mut HashMap::new())
        .ok_or("the bound is not computable on entry")?;
    let init = *entry
        .get(&iv.class)
        .ok_or("the counter has no value on entry")?;
    let coefficient = step / iv.step;
    let bound_on_entry = safe_bound(
        func,
        egraph,
        facts,
        init,
        bound_on_entry,
        index_cc,
        coefficient,
    )?;
    entry.insert(iv.class, bound_on_entry);
    let limit = rebuild_at_entry(egraph, addr, &entry, loop_defined, &mut HashMap::new())
        .ok_or("the address at the bound is not computable on entry")?;

    Ok(ExitTest {
        limit,
        cc: pointer_cc,
        counter_idx: iv.param_idx,
    })
}

impl ExitTest {
    /// Tests `pointer`, which carries the planned address, and removes the counter.
    pub(super) fn apply(
        self,
        func: &mut Function,
        egraph: &mut EGraph,
        facts: &LoopFacts,
        pointer: ClassId,
        extra_roots: &mut ExtraRoots,
    ) {
        let header = &mut func.blocks[facts.info.header_idx];
        let test = egraph.add_op(PureOp::Icmp(self.cc), &[pointer, self.limit]);
        if let Some(EffectfulOp::Branch { cond, cc, .. }) = header.ops.last_mut() {
            *cond = EffOperand::Class(test);
            *cc = self.cc;
        }
        extra_roots
            .entry(facts.edges.preheader_idx)
            .or_default()
            .push(self.limit);

        // Nothing reads the counter now: drop it from the header and every edge in.
        let kept: Vec<u32> = (0..header.param_types.len() as u32)
            .filter(|&p| p != self.counter_idx as u32)
            .collect();
        let header_id = header.id;
        keep_block_params(func, egraph, &BTreeMap::from([(header_id, kept)]));
    }
}

/// Why [`safe_bound`] refuses.
pub(super) const TOO_FAR: &str = "the address at the bound may wrap";

/// `bound`, or a value the loop's test cannot tell from it, whose address is
/// ordered against `addr(init)` the way `bound` is against `init`.
///
/// A user address is below `2^47` and at least `2^16` (`mmap_min_addr`), so
/// from an address the program may use, up to `2^46` bytes upwards and `2^16`
/// downwards stay clear of both ends of the address space. Further down is safe
/// only when the pointer descends and nothing but the test ends the loop: the
/// loop then addresses everything down to its bound.
///
/// Constants are checked. A runtime bound has two ways out of that range. On
/// the wrong side of `init` the loop runs no iteration, and any other bound
/// that runs none does as well, so it is clamped to the nearest one. On the
/// right side it is as far as its type or its known range lets it be, and a
/// 64-bit bound with neither is refused: a search told to stop at `i64::MAX` is
/// a program that means it.
fn safe_bound(
    func: &Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    init: ClassId,
    bound: ClassId,
    index_cc: CondCode,
    coefficient: i64,
) -> Result<ClassId, &'static str> {
    const UP: i128 = 1 << 46;
    const DOWN: i128 = 1 << 16;
    let loop_info = facts.info;

    let ends_only_at_the_test = loop_info
        .body
        .iter()
        .filter(|&&idx| idx != loop_info.header_idx)
        .all(|&idx| {
            func.blocks[idx].ops.last().is_some_and(|term| {
                let inside = |id: BlockId| loop_info.body.iter().any(|&i| func.blocks[i].id == id);
                match term {
                    EffectfulOp::Jump { target, .. } => inside(*target),
                    EffectfulOp::Branch {
                        bb_true, bb_false, ..
                    } => inside(*bb_true) && inside(*bb_false),
                    _ => false,
                }
            })
        });
    let reaches = |distance: i128| {
        let bytes = distance * i128::from(coefficient);
        (-DOWN < bytes && bytes < UP) || (-UP < bytes && bytes < 0 && ends_only_at_the_test)
    };

    let up = matches!(index_cc, CondCode::Slt | CondCode::Sle);
    let init_const = egraph.get_constant(init).map(|(k, _)| k);
    let bound_const = egraph.get_constant(bound).map(|(k, _)| k);
    let ty = egraph.class(bound).ty.clone();
    if matches!(index_cc, CondCode::Eq | CondCode::Ne) {
        // Wrapping keeps unequal addresses unequal until they are `2^64` bytes
        // apart.
        let farthest = match (init_const, bound_const) {
            (Some(from), Some(to)) => (i128::from(to) - i128::from(from)).abs(),
            _ => 1i128 << ty.bit_width(),
        };
        return if farthest * i128::from(coefficient).abs() < 1 << 64 {
            Ok(bound)
        } else {
            Err(TOO_FAR)
        };
    }
    if let (Some(from), Some(to)) = (init_const, bound_const) {
        let distance = i128::from(to) - i128::from(from);
        // The wrong side: no iteration runs, so nothing is addressed.
        let runs = if up { distance >= 0 } else { distance <= 0 };
        let bytes = distance * i128::from(coefficient);
        return if (runs && reaches(distance)) || bytes.abs() < DOWN {
            Ok(bound)
        } else {
            Err(TOO_FAR)
        };
    }

    // How far the bound can be from `init` on the side the loop runs towards.
    let largest = largest_value(
        func,
        egraph,
        &|| &facts.shape.preds,
        bound,
        &mut BTreeMap::new(),
    )
    .filter(|&most| most < 1 << (ty.bit_width() - 1));
    let span = 1i128 << ty.bit_width();
    let farthest = match (largest, init_const) {
        // Both ends known not to be negative.
        (Some(most), Some(0..)) if up => i128::from(most),
        _ => span,
    };
    if !reaches(if up { farthest } else { -farthest }) {
        return Err(TOO_FAR);
    }

    // The nearest bound that runs no iteration: `init` for a strict order, one
    // short of it for the others, which needs a constant to step back from.
    let min = -1i64 << (ty.bit_width() - 1);
    let nearest = match index_cc {
        CondCode::Slt | CondCode::Sgt => init,
        _ => {
            let from = init_const.ok_or("an inclusive bound with a runtime start")?;
            let (last, back) = if up { (min, -1) } else { (!min, 1) };
            if from == last {
                return Err(TOO_FAR);
            }
            egraph.add_op(PureOp::Iconst(from + back, ty), &[])
        }
    };
    // Already no lower than a start at zero or just before it.
    if up && largest.is_some() && egraph.get_constant(nearest).is_some_and(|(k, _)| k <= 0) {
        return Ok(bound);
    }
    crate::trace::fired("lsr-bound-clamped");
    let cc = if up { CondCode::Slt } else { CondCode::Sgt };
    let beyond = egraph.add_op(PureOp::Icmp(cc), &[bound, nearest]);
    Ok(egraph.add_op(PureOp::Select(cc), &[beyond, nearest, bound]))
}

/// Whether anything but the header's branch condition and the back edges'
/// own argument for it reads the counter `iv`, directly or through anything
/// computed from it. The loop's loads and stores at `carried` count as reading a pointer.
/// One after the loop keeps the address it has, which the counter's last value is part of.
pub(super) fn index_is_read_elsewhere(
    func: &Function,
    egraph: &EGraph,
    facts: &LoopFacts,
    iv: &InductionVar,
    carried: &BTreeSet<ClassId>,
    extra_roots: &ExtraRoots,
) -> bool {
    let LoopFacts { info, edges, .. } = facts;
    let header_idx = info.header_idx;
    let header_id = func.blocks[header_idx].id;
    let mut roots: Vec<ClassId> = extra_roots.values().flatten().copied().collect();
    for (idx, block) in func.blocks.iter().enumerate() {
        let in_loop = info.body.contains(&idx);
        let is_carried = |addr: &EffOperand| {
            in_loop && carried.contains(&egraph.unionfind.find_immutable(addr.class()))
        };
        for op in &block.ops {
            let edge_args = |target: BlockId, args: &TermArgs, roots: &mut Vec<ClassId>| {
                let into_header = target == header_id && edges.latch_indices.contains(&idx);
                roots.extend(
                    args.class_ids()
                        .enumerate()
                        .filter(|&(pos, _)| !(into_header && pos == iv.param_idx))
                        .map(|(_, c)| c),
                );
            };
            match op {
                EffectfulOp::Branch {
                    cond,
                    bb_true,
                    bb_false,
                    true_args,
                    false_args,
                    ..
                } => {
                    if idx != header_idx {
                        roots.push(cond.class());
                    }
                    edge_args(*bb_true, true_args, &mut roots);
                    edge_args(*bb_false, false_args, &mut roots);
                }
                EffectfulOp::Jump { target, args } => edge_args(*target, args, &mut roots),
                EffectfulOp::Load { addr, .. } if is_carried(addr) => {}
                EffectfulOp::Store { addr, val, .. } if is_carried(addr) => roots.push(val.class()),
                other => other.for_each_class_id(|c| roots.push(c)),
            }
        }
    }

    let target = egraph.unionfind.find_immutable(iv.class);
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    while let Some(c) = roots.pop() {
        let c = egraph.unionfind.find_immutable(c);
        if c == target {
            return true;
        }
        if c == ClassId::NONE || !seen.insert(c) {
            continue;
        }
        for node in &egraph.class(c).nodes {
            roots.extend(
                node.children
                    .iter()
                    .copied()
                    .filter(|&k| k != ClassId::NONE),
            );
        }
    }
    false
}
