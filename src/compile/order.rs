//! The order each block's instructions run in, settled before allocation so that
//! the allocator measures liveness on the order that is emitted.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::{ClassVRegMap, VReg};
use crate::ir::effectful::EffectfulOp;
use crate::ir::op::{Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::regalloc::build_vreg_classes_from_all_blocks;
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;
use crate::verify::{self, VerifyLevel};

use super::barrier::{
    append_terminator_args, assign_barrier_groups, build_barrier_context,
    populate_effectful_operands,
};
use super::list_schedule::{self, Block};
use super::state::FnState;
use super::{CompileError, cfg, flags_remat};

/// The barrier group each VReg of one block was placed in.
pub(super) type BlockGroups = BTreeMap<VReg, usize>;

/// Panics when a schedule names a VReg with no type.
///
/// A missing type is not a pessimism. Lowering sizes an instruction by its
/// result's type, so a compare of 32-bit values with none recorded would be
/// emitted on the full registers and see whatever their upper halves hold.
pub(super) fn assert_every_vreg_is_typed(st: &FnState) {
    for (block_idx, sched) in st.schedules.iter().enumerate() {
        for inst in sched {
            let result = (!inst.op.has_no_result()).then_some(&inst.dst);
            for vreg in result.into_iter().chain(&inst.operands) {
                assert!(
                    st.vreg_types.contains_key(vreg),
                    "{}: block {block_idx}: {inst:?} names {vreg:?}, which has no type",
                    st.func.name,
                );
            }
        }
    }
}

/// Settles the order of each block's instructions around its loads, stores and calls.
///
/// They come in the order linearization emitted them, definitions first, which says
/// nothing of the effectful ops: a value a load produces has to come after that load, and
/// a call's arguments before the call. `list_schedule` decides both that and which order
/// holds the fewest registers. Without it, at `-O0`, each instruction goes in the earliest
/// group between two effectful ops that satisfies both: a second implementation, for
/// `run_diff.sh` to compare. `snapshots` is the class map of each block.
///
/// Returns the groups, which [`attach_effectful_operands`] places the stores by.
pub(super) fn order_blocks(st: &mut FnState, snapshots: &[ClassVRegMap]) -> Vec<BlockGroups> {
    let func = st.func;
    let mut groups = Vec::with_capacity(func.blocks.len());
    for (block_idx, block) in func.blocks.iter().enumerate() {
        let branch_cond = match block.ops.last() {
            Some(EffectfulOp::Branch { cond, .. }) => cond.vreg(),
            _ => None,
        };
        let sched = &st.schedules[block_idx];
        let (result_of, arg_of) =
            build_barrier_context(block, st.egraph, &snapshots[block_idx], sched);
        let (mut ordered, mut group) = if st.opts.enable_list_scheduling {
            list_schedule::order(&Block {
                insts: sched,
                effectful: &block.ops[..block.non_term_count()],
                result_of: &result_of,
                overwritten: &cfg::overwritten_params(func, block_idx),
                branch_cond,
                flags: &flags_among(sched, &st.vreg_types),
            })
        } else {
            let group = assign_barrier_groups(sched, &result_of, &arg_of);
            (sort_by_group(sched, &group), group)
        };
        if let Some(vreg) = branch_cond {
            let dst = st.fresh_vreg();
            group.insert(dst, block.non_term_count());
            ordered.push(ScheduledInst {
                op: Op::Pseudo(PseudoOp::BranchCond),
                dst,
                operands: vec![vreg],
                line: Line::NONE,
            });
        }
        st.schedules[block_idx] = ordered;

        if trace::enabled_for("sched", &func.name) {
            tracing::debug!(
                target: "blitz::sched",
                "[{}] block {block_idx} ordered:\n{}",
                func.name,
                trace::format_schedule(&st.schedules[block_idx], Some(&group)),
            );
        }
        groups.push(group);
    }
    groups
}

/// The values of `sched` that EFLAGS holds.
fn flags_among(sched: &[ScheduledInst], types: &BTreeMap<VReg, Type>) -> BTreeSet<VReg> {
    let defined = sched.iter().map(|inst| inst.dst);
    defined
        .filter(|v| types.get(v) == Some(&Type::Flags))
        .collect()
}

/// Sorts a block by group, keeping the order it came in within one.
///
/// A load's or call's result comes first in its group: its register is occupied
/// from the effectful op at the group's start, and a later position would let the
/// allocator give that register away. A reload comes first for the same reason. A call's
/// second result comes right after the first.
fn sort_by_group(sched: &[ScheduledInst], group: &BlockGroups) -> Vec<ScheduledInst> {
    let mut sorted = sched.to_vec();
    // A stable sort, so equal keys keep their order.
    sorted.sort_by_key(|inst| {
        let within: u8 = match inst.op {
            Op::Pure(PureOp::Param(_, _)) => 0,
            Op::Pseudo(
                PseudoOp::LoadResult(_, _)
                | PseudoOp::CallResult(..)
                | PseudoOp::SyncResult(..)
                | PseudoOp::SpillLoad(_)
                | PseudoOp::XmmSpillLoad(_),
            ) => 1,
            Op::Pseudo(PseudoOp::SecondResult(..)) => 2,
            _ => 3,
        };
        (group.get(&inst.dst).copied().unwrap_or(0), within)
    });
    sorted
}

/// Moves the parameter markers to the front of their block.
///
/// A marker computes nothing: its value is in its register when the block
/// starts, put there by the ABI or by a predecessor's phi copy. Liveness reads a
/// definition's position as the start of a live range, so a marker left next to
/// its use would leave the register looking free over the earlier part of the
/// block, and the allocator would hand it to something defined there.
pub(super) fn hoist_param_markers(schedules: &mut [Vec<ScheduledInst>]) {
    for sched in schedules {
        sched.sort_by_key(|inst| {
            !matches!(
                inst.op,
                Op::Pure(PureOp::Param(_, _) | PureOp::BlockParam(_, _, _))
            )
        });
    }
}

/// Repeats a comparison wherever something wrote EFLAGS between it and a reader,
/// since flags cannot be spilled.
///
/// Before allocation, so that the operands of a repeated compare are live up to
/// it in the graph the allocator colours.
pub(super) fn rematerialize_flags(st: &mut FnState) {
    let name = &st.func.name;
    let classes = build_vreg_classes_from_all_blocks(&st.schedules);
    let repeated = flags_remat::remat_flags(
        &mut st.schedules,
        &classes,
        &mut st.vreg_types,
        &mut st.next_vreg,
    );
    if repeated > 0 {
        trace::fired("flags-remat");
        if trace::enabled_for("sched", name) {
            eprintln!("[sched] {name}: re-emitted {repeated} comparison(s) for stale flags");
        }
    }
    // EFLAGS is in no register file, so nothing later can see a consumer reading
    // the wrong flags: they are written on every path to it, by the wrong
    // instruction.
    if verify::level() != VerifyLevel::Off {
        let errors = verify::verify_flags_liveness(&st.schedules, &classes);
        assert!(
            errors.is_empty(),
            "flags liveness broken in '{name}' after flags_remat:\n  - {}",
            errors.join("\n  - ")
        );
    }
}

/// Puts the operands of every effectful op and terminator on the pseudo
/// instruction that stands for it.
///
/// Liveness, the splitter and coalescing then see and rewrite them like any
/// other instruction's operands. They are the VRegs the CFG states, which were
/// chosen per block.
///
/// From here on a schedule lists everything its block runs. [`rematerialize_flags`] relies
/// on that: a call without a result has no other entry, and it overwrites the flags.
/// `groups` are those [`order_blocks`] returned for the schedules as they stand.
pub(super) fn attach_effectful_operands(
    st: &mut FnState,
    groups: Vec<BlockGroups>,
) -> Result<(), CompileError> {
    let func = st.func;
    for (block_idx, (block, mut group)) in func.blocks.iter().zip(groups).enumerate() {
        let sched = &mut st.schedules[block_idx];
        let effectful = &block.ops[..block.non_term_count()];
        if !effectful.is_empty() {
            populate_effectful_operands(sched, effectful, &mut group, &mut st.next_vreg);
        }
        if let Some(terminator) = block.ops.last() {
            append_terminator_args(sched, terminator, &mut st.next_vreg).map_err(|message| {
                CompileError::new("terminator-args", &func.name, message).in_block(block.id)
            })?;
        }
    }
    Ok(())
}
