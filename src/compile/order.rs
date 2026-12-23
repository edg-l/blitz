//! The order each block's instructions run in, settled before allocation so that
//! the allocator measures liveness on the order that is emitted.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::{ClassVRegMap, VReg, VRegInst};
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::Function;
use crate::ir::op::{Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::regalloc::build_vreg_classes_from_all_blocks;
use crate::schedule::scheduler::{ScheduleDag, ScheduledInst, schedule, schedule_in_order};
use crate::trace;
use crate::verify::{self, VerifyLevel};

use super::barrier::{
    self, append_terminator_args, assign_barrier_groups, build_barrier_context,
    populate_effectful_operands,
};
use super::late_reads::LateReads;
use super::state::FnState;
use super::{CompileError, CompileOptions, cfg, flags_remat};

/// The barrier group each VReg of one block was placed in.
pub(super) type BlockGroups = BTreeMap<VReg, usize>;

/// Schedules each block on its own, by its data dependences alone.
pub(super) fn schedule_blocks(
    func: &Function,
    block_insts: &[Vec<VRegInst>],
    opts: &CompileOptions,
) -> Vec<Vec<ScheduledInst>> {
    block_insts
        .iter()
        .enumerate()
        .map(|(block_idx, insts)| {
            if !opts.enable_list_scheduling {
                return schedule_in_order(insts);
            }
            let mut dag = ScheduleDag::build(insts);
            let block = &func.blocks[block_idx];
            let each = insts
                .iter()
                .map(|i| (&i.op, i.dst, i.operands.iter().flatten().copied().collect()));
            let reads = LateReads::of(each, &block.ops[..block.non_term_count()]);
            for (param, next) in cfg::overwritten_params(func, block_idx) {
                dag.read_before_overwritten(reads.insts(param), next);
            }
            schedule(&dag)
        })
        .collect()
}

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

/// Moves each block's pure instructions between its loads, stores and calls.
///
/// The scheduler sees data dependences only. A value a load produces has to come
/// after that load, and a call's arguments before the call, so each instruction
/// is given the group between two effectful ops that satisfies both, and the
/// block is sorted by group. `snapshots` is the class map of each block.
///
/// Returns the groups, which [`attach_effectful_operands`] places the stores by.
pub(super) fn order_by_barriers(st: &mut FnState, snapshots: &[ClassVRegMap]) -> Vec<BlockGroups> {
    let func = st.func;
    let mut groups = vec![BlockGroups::new(); func.blocks.len()];
    for (block_idx, block) in func.blocks.iter().enumerate() {
        let branch_cond = match block.ops.last() {
            Some(EffectfulOp::Branch { cond, .. }) => Some(cond.vreg()),
            _ => None,
        };
        if block.non_term_count() == 0 && branch_cond.is_none() {
            continue; // Nothing constrains the order.
        }
        let branch_cond = branch_cond.flatten();

        let sched = &st.schedules[block_idx];
        let group = group_block(st, block_idx, &snapshots[block_idx], sched, branch_cond);
        let chain = branch_flags_chain(sched, branch_cond);
        let mut reordered = sort_by_group(sched, &group, &chain);
        if let Some(vreg) = branch_cond {
            reordered.push(ScheduledInst {
                op: Op::Pseudo(PseudoOp::BranchCond),
                dst: st.fresh_vreg(),
                operands: vec![vreg],
                line: Line::NONE,
            });
        }
        st.schedules[block_idx] = reordered;

        if trace::enabled_for("sched", &func.name) {
            tracing::debug!(
                target: "blitz::sched",
                "[{}] block {block_idx} after barrier sort:\n{}",
                func.name,
                trace::format_schedule(&st.schedules[block_idx], Some(&group)),
            );
        }
        groups[block_idx] = group;
    }
    groups
}

/// Assigns every instruction of one block to a barrier group.
fn group_block(
    st: &FnState,
    block_idx: usize,
    snapshot: &ClassVRegMap,
    sched: &[ScheduledInst],
    branch_cond: Option<VReg>,
) -> BlockGroups {
    let block = &st.func.blocks[block_idx];
    let effectful = &block.ops[..block.non_term_count()];
    let (result_of, arg_of) = if effectful.is_empty() {
        (BTreeMap::new(), BTreeMap::new())
    } else {
        build_barrier_context(block, st.egraph, snapshot, sched)
    };
    let overwritten = cfg::overwritten_params(st.func, block_idx);
    let mut group = assign_barrier_groups(sched, &result_of, &arg_of, effectful, &overwritten);
    if st.opts.enable_list_scheduling {
        barrier::sink_terminator_values(
            sched,
            effectful,
            &result_of,
            &arg_of,
            branch_cond,
            &mut group,
        );
    }
    group
}

/// The instructions that compute the branch's flags: the flags projection and
/// the ALU op it projects.
///
/// They sort to the end of their group, next to the branch, where nothing else
/// can write EFLAGS in between. The operands feeding them stay where the
/// scheduler put them.
///
/// Empty when an instruction outside the chain reads a member of it, as in
/// `n = n - 1; ... while (n > 0)`. Moving the chain would put that reader before
/// its operand's definition. The chain then stays where the dependences put it,
/// and `flags_remat` repeats the compare if something writes EFLAGS after it.
fn branch_flags_chain(sched: &[ScheduledInst], branch_cond: Option<VReg>) -> BTreeSet<VReg> {
    let Some(flags) = branch_cond else {
        return BTreeSet::new();
    };
    let mut chain = BTreeSet::from([flags]);
    if let Some(projection) = sched.iter().find(|inst| inst.dst == flags)
        && matches!(projection.op, Op::Pure(PureOp::Proj1))
    {
        chain.extend(&projection.operands);
    }
    let read_outside = sched
        .iter()
        .any(|inst| !chain.contains(&inst.dst) && inst.operands.iter().any(|v| chain.contains(v)));
    if read_outside {
        chain.clear();
    }
    chain
}

/// Sorts a block by group, keeping the scheduler's order within one.
///
/// A load's or call's result comes first in its group: its register is occupied
/// from the effectful op at the group's start, and a later position would let the
/// allocator give that register away. A reload comes first for the same reason.
fn sort_by_group(
    sched: &[ScheduledInst],
    group: &BlockGroups,
    branch_chain: &BTreeSet<VReg>,
) -> Vec<ScheduledInst> {
    let mut sorted = sched.to_vec();
    // A stable sort, so equal keys keep the scheduler's order.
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
            _ if branch_chain.contains(&inst.dst) => 3,
            _ => 2,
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
pub(super) fn attach_effectful_operands(
    st: &mut FnState,
    groups: &mut [BlockGroups],
) -> Result<(), CompileError> {
    let func = st.func;
    for (block_idx, block) in func.blocks.iter().enumerate() {
        let sched = &mut st.schedules[block_idx];
        let effectful = &block.ops[..block.non_term_count()];
        if !effectful.is_empty() {
            let group = &mut groups[block_idx];
            barrier::group_by_position(sched, group);
            populate_effectful_operands(sched, effectful, group, &mut st.next_vreg);
        }
        if let Some(terminator) = block.ops.last() {
            append_terminator_args(sched, terminator, &mut st.next_vreg).map_err(|message| {
                CompileError::new("terminator-args", &func.name, message).in_block(block.id)
            })?;
        }
    }
    Ok(())
}
