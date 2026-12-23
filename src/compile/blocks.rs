//! Lowers each allocated block to machine instructions, in layout order.

use std::collections::BTreeMap;

use crate::emit::const_mul::expand_const_muls;
use crate::emit::lines::LinedInst;
use crate::emit::peephole::peephole;
use crate::emit::phi_elim::copy_step_insts;
use crate::ir::effectful::BlockId;
use crate::ir::op::{Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::regalloc::build_vreg_classes_from_all_blocks;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{ArgLoc, SCRATCH_GPR, sequentialize_copies};
use crate::x86::inst::{LabelId, MachInst, OpSize};
use crate::x86::reg::{Reg, RegClass};

use super::barrier::terminator_arg_operands;
use super::cfg;
use super::effectful::{SchedulePos, lower_effectful_op};
use super::lower::{BlockFacts, lower_block_pure_ops};
use super::state::LowerCtx;
use super::tail_call::TailCall;
use super::terminator::{TerminatorSite, lower_terminator};
use super::{BlockItem, CompileError};

/// The blocks' machine code, in layout order.
pub(super) struct LoweredBlocks {
    pub items: Vec<Vec<BlockItem>>,
    /// Edge copies a branch moved out of its block, each behind its own label.
    pub out_of_line: Vec<BlockItem>,
}

/// Lowers every block. `tail_calls` says, by block index, which blocks leave the
/// function through their last call.
pub(super) fn lower_blocks(
    ctx: &LowerCtx,
    layout_order: &[usize],
    tail_calls: &[Option<TailCall>],
) -> Result<LoweredBlocks, CompileError> {
    let func = ctx.st.func;
    let loop_depths = cfg::block_loop_depths(func);
    // A block's label is its id. The labels made here come after all of those.
    let mut next_label: LabelId = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let mut lowered = LoweredBlocks {
        items: Vec::with_capacity(layout_order.len()),
        out_of_line: Vec::new(),
    };
    for (layout_pos, &block_idx) in layout_order.iter().enumerate() {
        let block = &func.blocks[block_idx];
        let schedule = &ctx.regs.per_block_insts[block_idx];
        if cfg!(debug_assertions) {
            assert_operands_are_assigned(ctx, block_idx, schedule);
        }

        let mut insts: Vec<LinedInst> = entry_param_moves(ctx, schedule, layout_pos == 0)
            .into_iter()
            .map(|inst| (inst, Line::NONE))
            .collect();
        lower_body(ctx, block_idx, tail_calls[block_idx], &mut insts)?;

        // A tail call has already left, so the `Ret` behind it is unreachable.
        let term_items = if tail_calls[block_idx].is_some() {
            Vec::new()
        } else {
            let next_block: Option<BlockId> = layout_order
                .get(layout_pos + 1)
                .map(|&next| func.blocks[next].id);
            let args: BTreeMap<_, _> = terminator_arg_operands(schedule).into_iter().collect();
            let site = TerminatorSite {
                block_idx,
                next_block,
                args: &args,
                loop_depths: &loop_depths,
            };
            lower_terminator(
                ctx,
                block.ops.last().expect("block must have terminator"),
                &site,
                &mut next_label,
                &mut lowered.out_of_line,
            )?
        };

        if ctx.st.opts.enable_peephole {
            // The terminator's own instructions, up to its first label, are
            // context: the phi copies end a register's live range and the branch
            // reads the flags. Past a label, code is reachable from elsewhere.
            let tail: Vec<MachInst> = term_items
                .iter()
                .map_while(|item| match item {
                    BlockItem::Inst(inst, _) => Some(inst.clone()),
                    BlockItem::BindLabel(_) => None,
                })
                .collect();
            insts = peephole(insts, &tail);
        }
        if ctx.st.opts.enable_const_mul {
            insts = expand_const_muls(insts, ctx.latency_bound.contains(&block_idx));
        }
        let mut items: Vec<BlockItem> = insts
            .into_iter()
            .map(|(inst, line)| BlockItem::Inst(inst, line))
            .collect();
        items.extend(term_items);
        lowered.items.push(items);
    }
    Ok(lowered)
}

/// Lowers everything before the terminator, in schedule order.
///
/// That order is the one the allocator measured liveness on, so nothing here may
/// move an instruction. A barrier instruction stands for its effectful op and
/// takes the op's place. The runs between barriers are pure ops.
fn lower_body(
    ctx: &LowerCtx,
    block_idx: usize,
    tail_call: Option<TailCall>,
    out: &mut Vec<LinedInst>,
) -> Result<(), CompileError> {
    let block = &ctx.st.func.blocks[block_idx];
    let schedule = &ctx.regs.per_block_insts[block_idx];
    let effectful = &block.ops[..block.non_term_count()];
    // Read off the whole block: a projection is often in a different run from the
    // op it projects.
    let facts = BlockFacts::of(schedule);

    let mut run_start = 0;
    let mut barriers = 0;
    for (pos, inst) in schedule.iter().enumerate() {
        if !inst.op.is_barrier() {
            continue;
        }
        lower_block_pure_ops(ctx, &schedule[run_start..pos], &facts, out)?;
        run_start = pos + 1;
        // Barriers stand in the order of their ops.
        let op = effectful.get(barriers).ok_or_else(|| {
            ctx.error(
                "lowering",
                format!("barrier {inst:?} stands for no effectful op"),
            )
            .in_block(block.id)
        })?;
        let tail_call = tail_call.filter(|_| barriers + 1 == effectful.len());
        let lowered = lower_effectful_op(ctx, op, SchedulePos { block_idx, pos }, tail_call)?;
        out.extend(lowered.into_iter().map(|inst| (inst, op.line())));
        barriers += 1;
    }
    lower_block_pure_ops(ctx, &schedule[run_start..], &facts, out)?;
    if barriers != effectful.len() {
        return Err(ctx
            .error(
                "lowering",
                format!(
                    "{barriers} barrier instructions for {} effectful ops",
                    effectful.len()
                ),
            )
            .in_block(block.id));
    }
    Ok(())
}

/// Moves register parameters from their ABI registers to the ones the allocator
/// chose, before anything else in the block.
///
/// These are one parallel copy. Every parameter is in its ABI register before
/// the first instruction runs, so a move writing one parameter's destination can
/// be reading another's source.
///
/// 64 bits wide, since SysV makes the caller extend a sub-word argument to the
/// full register and the callee may use that.
fn entry_param_moves(ctx: &LowerCtx, schedule: &[ScheduledInst], is_entry: bool) -> Vec<MachInst> {
    let mut copies: Vec<(Reg, Reg)> = Vec::new();
    for inst in schedule {
        if let Op::Pure(PureOp::Param(param_idx, _)) = inst.op
            && !ctx.param_vregs.contains(&inst.dst)
            && let Some(&ArgLoc::Reg(abi_reg)) = ctx.st.arg_locs.get(param_idx as usize)
            && let Some(dst) = ctx.regs.reg(inst.dst)
        {
            copies.push((abi_reg, dst));
        }
    }
    if is_entry {
        for &(vreg, abi_reg) in &ctx.regs.unprecolored_params {
            if let Some(dst) = ctx.regs.reg(vreg) {
                copies.push((abi_reg, dst));
            }
        }
    }
    // A parameter can be in both lists, and one copy named twice is one copy.
    // `sequentialize_copies` refuses a repeated destination, which then means
    // two values bound for one register.
    copies.sort_unstable();
    copies.dedup();
    sequentialize_copies(&copies, SCRATCH_GPR)
        .into_iter()
        .flat_map(|step| copy_step_insts(step, OpSize::S64))
        .collect()
}

/// Panics when an instruction reads a VReg the allocator placed nowhere.
///
/// Flags are exempt: they name EFLAGS, which no allocation hands out.
fn assert_operands_are_assigned(ctx: &LowerCtx, block_idx: usize, schedule: &Vec<ScheduledInst>) {
    let classes = build_vreg_classes_from_all_blocks(std::slice::from_ref(schedule));
    for inst in schedule {
        if matches!(
            inst.op,
            Op::Pseudo(
                PseudoOp::StoreBarrier | PseudoOp::SyncBarrier(_) | PseudoOp::VoidCallBarrier(..)
            )
        ) {
            continue;
        }
        for operand in &inst.operands {
            assert!(
                classes.get(operand) == Some(&RegClass::Flags)
                    || ctx.regs.assignment.contains_key(operand),
                "'{}': block {block_idx}: {inst:?} reads {operand:?}, which has no assignment",
                ctx.st.func.name,
            );
        }
    }
}
