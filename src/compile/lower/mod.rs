//! Lowers each run of pure ops to machine instructions.

mod memory;
mod op;

use std::collections::BTreeSet;

use super::CompileError;
use super::state::LowerCtx;
use crate::egraph::extract::VReg;
use crate::emit::lines::LinedInst;
use crate::emit::phi_elim::copy_step_insts;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::regalloc::interference::division_results;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{ArgLoc, CopyStep, SCRATCH_GPR, sequentialize_copies};
use crate::x86::addr::Addr;
use crate::x86::inst::{MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

pub(super) use memory::{
    load, slot_addr_in, slot_load, slot_store, spill_addr, store, user_slot_addr,
};
use op::PlacedOp;

/// What lowering a run of pure ops has to know about the rest of its block.
///
/// Lowering runs on each run of pure ops between two barriers, and an ALU op and
/// its `Proj0` can land in different runs. Read off the run alone, the op would
/// look dead and lose its result.
pub(super) struct BlockFacts {
    /// The pairs that are a division's results, which RAX and RDX hold.
    div_results: BTreeSet<VReg>,
    /// Every VReg some instruction reads as a value: anything but a `Proj1`,
    /// which takes only the flags. Besides `Proj0`, a split pair's spill store
    /// reads the value.
    value_read: BTreeSet<VReg>,
}

impl BlockFacts {
    pub(super) fn of(schedule: &[ScheduledInst]) -> Self {
        BlockFacts {
            div_results: division_results(schedule),
            value_read: schedule
                .iter()
                .filter(|inst| !matches!(inst.op, Op::Pure(PureOp::Proj1)))
                .flat_map(|inst| inst.operands.iter().copied())
                .collect(),
        }
    }
}

/// Lowers a run of pure ops, spill traffic among them, onto the end of `out`.
///
/// The markers whose value something else produces emit nothing: parameters,
/// barriers and the terminator's operands.
pub(super) fn lower_block_pure_ops(
    ctx: &LowerCtx,
    insts: &[ScheduledInst],
    facts: &BlockFacts,
    out: &mut Vec<LinedInst>,
) -> Result<(), CompileError> {
    let mut rest = insts;
    while let Some((inst, after)) = rest.split_first() {
        rest = after;
        let mut result: Vec<MachInst> = Vec::new();
        match &inst.op {
            Op::Pure(PureOp::Param(index, ty)) => {
                result.extend(stack_param_load(ctx, inst, *index, ty)?);
            }
            op if op.is_param_marker() || op.is_barrier() => {}
            Op::Pseudo(PseudoOp::TerminatorArgs(_) | PseudoOp::BranchCond) => {}
            Op::Pseudo(PseudoOp::StackAddr(slot)) => {
                if let Some(dst) = ctx.regs.reg(inst.dst) {
                    result.push(MachInst::Lea {
                        size: OpSize::S64,
                        dst: Operand::Reg(dst),
                        addr: user_slot_addr(ctx, *slot),
                    });
                }
            }
            Op::Pseudo(PseudoOp::SecondResult(_, ty, from)) => {
                if let Some(to) = ctx.regs.reg(inst.dst) {
                    result.extend(value_move(ty, *from, to));
                }
            }
            op if op.spill_slot().is_some() => result.push(spill_move(ctx, inst)?),
            op => {
                result.extend(lower_value_op(ctx, inst, facts)?);
                if let Some(ty) = op.rax_rdx_halves() {
                    let size = OpSize::from_int_type(ty);
                    let projections = after
                        .iter()
                        .take_while(|p| p.op.is_projection() && p.operands[..] == [inst.dst])
                        .count();
                    let (own, after) = after.split_at(projections);
                    result.extend(division_result_copies(ctx, own, size));
                    rest = after;
                }
            }
        }
        out.extend(result.into_iter().map(|made| (made, inst.line)));
    }
    Ok(())
}

/// Loads a parameter the caller passed on the stack (System V AMD64 ABI 3.2.3), or computes
/// one that is an address there, if its value is wanted in a register. The entry moves handle the others.
fn stack_param_load(
    ctx: &LowerCtx,
    inst: &ScheduledInst,
    index: u32,
    ty: &Type,
) -> Result<Option<MachInst>, CompileError> {
    let Some(dst) = ctx.regs.reg(inst.dst) else {
        return Ok(None);
    };
    let (offset, is_address) = match ctx.st.arg_locs.get(index as usize) {
        Some(ArgLoc::Stack { offset }) => (*offset, false),
        Some(ArgLoc::Address { offset }) => (*offset, true),
        Some(ArgLoc::Reg(_)) => return Ok(None),
        None => {
            return Err(ctx.error("lowering", format!("{inst:?} names no parameter")));
        }
    };
    let base = ctx.frame.spill_base;
    let addr = Addr::new(Some(base), None, 1, ctx.frame.cfa_offset() + offset);
    Ok(Some(if is_address {
        MachInst::Lea {
            size: OpSize::S64,
            dst: Operand::Reg(dst),
            addr,
        }
    } else {
        load(ty, dst, addr)
    }))
}

/// `slot_store` and `slot_load` size both ends of a slot from what it holds.
fn spill_move(ctx: &LowerCtx, inst: &ScheduledInst) -> Result<MachInst, CompileError> {
    let slot = inst.op.spill_slot().expect("the caller found a slot") as u32;
    // A store defines nothing, and a load defines what it reads back.
    let is_store = inst.op.has_no_result();
    let moved = if is_store {
        inst.operands.first().copied()
    } else {
        Some(inst.dst)
    };
    let reg = moved.and_then(|v| ctx.regs.reg(v)).ok_or_else(|| {
        ctx.error(
            "lowering",
            format!("{inst:?} moves a value that has no register"),
        )
    })?;
    Ok(if is_store {
        slot_store(ctx.frame, &ctx.st.slots, slot, reg)
    } else {
        slot_load(ctx.frame, &ctx.st.slots, slot, reg)
    })
}

fn lower_value_op(
    ctx: &LowerCtx,
    inst: &ScheduledInst,
    facts: &BlockFacts,
) -> Result<Vec<MachInst>, CompileError> {
    let srcs: Vec<Option<Reg>> = inst.operands.iter().map(|&v| ctx.regs.reg(v)).collect();
    let fail = |what: &str| {
        ctx.error(
            "lowering",
            format!("{what}: {inst:?} has registers {srcs:?}"),
        )
    };
    if inst.op.is_projection() && facts.div_results.contains(&inst.operands[0]) {
        // By now another instruction may own RAX or RDX.
        return Err(fail("a division's projection does not follow it"));
    }
    // Guessing a width compares a zero-extended negative number as a large
    // positive one, so a pass that made a VReg has to say what it holds.
    let ty = ctx
        .st
        .vreg_types
        .get(&inst.dst)
        .ok_or_else(|| fail("the result has no recorded type, so its width is unknown"))?;
    let size = value_size(ty);

    // A subtraction whose difference nobody reads is a compare, which spares the
    // copy and the register the difference would take.
    if inst.op == Op::Mach(MachOp::X86Sub)
        && !facts.value_read.contains(&inst.dst)
        && let [Some(a), Some(b)] = srcs[..]
    {
        return Ok(vec![MachInst::CmpRR {
            size,
            dst: Operand::Reg(a),
            src: Operand::Reg(b),
        }]);
    }
    PlacedOp {
        op: &inst.op,
        size,
        dst: ctx.regs.reg(inst.dst),
        srcs: &srcs,
        cpu: ctx.st.opts.cpu,
        is_ymm: *ty == Type::V256,
    }
    .lower()
    .map_err(|what| fail(&what))
}

/// The width a value of type `ty` has in a general register. A pair's is its
/// first half's. Flags and floats are in none, and no lowering asks.
fn value_size(ty: &Type) -> OpSize {
    match ty {
        Type::Pair(value, _) => value_size(value),
        ty if ty.is_integer() => OpSize::from_int_type(ty),
        _ => OpSize::S64,
    }
}

/// The instructions that move a value of type `ty` from one register to another, which are
/// none when they are the same.
pub(super) fn value_move(ty: &Type, from: Reg, to: Reg) -> Vec<MachInst> {
    if from == to {
        return Vec::new();
    }
    copy_step_insts(CopyStep::Move(from, to), value_size(ty))
}

/// Takes a division's results out of RAX and RDX as one parallel copy. Taken one
/// at a time, the first could be written over the other.
fn division_result_copies(
    ctx: &LowerCtx,
    projections: &[ScheduledInst],
    size: OpSize,
) -> Vec<MachInst> {
    let mut copies: Vec<(Reg, Reg)> = Vec::new();
    for p in projections {
        let from = if p.op == Op::Pure(PureOp::Proj0) {
            Reg::RAX
        } else {
            Reg::RDX
        };
        // No register means the result is dead here.
        if let Some(to) = ctx.regs.reg(p.dst)
            && to != from
        {
            copies.push((from, to));
        }
    }
    sequentialize_copies(&copies, SCRATCH_GPR)
        .into_iter()
        .flat_map(|step| copy_step_insts(step, size))
        .collect()
}
