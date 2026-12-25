//! Moves between registers and memory, and where each frame slot is.

use crate::compile::state::LowerCtx;
use crate::ir::types::Type;
use crate::regalloc::slots::{CELL_BYTES, SlotAllocator};
use crate::x86::abi::FrameLayout;
use crate::x86::addr::Addr;
use crate::x86::inst::{MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

/// Reads a value of type `ty`.
///
/// A byte or a word is zero-extended. Writing part of a register would leave the
/// rest of it, and wait for whatever wrote that.
pub(in crate::compile) fn load(ty: &Type, dst: Reg, addr: Addr) -> MachInst {
    let dst = Operand::Reg(dst);
    match ty {
        Type::F32 => MachInst::MovssRM { dst, addr },
        Type::F64 => MachInst::MovsdRM { dst, addr },
        Type::V128 => MachInst::MovdquRM { dst, addr },
        Type::V256 => MachInst::YmmLoad { dst, addr },
        Type::I8 => MachInst::MovzxBRM { dst, addr },
        Type::I16 => MachInst::MovzxWRM { dst, addr },
        _ => MachInst::MovRM {
            size: OpSize::from_int_type(ty),
            dst,
            addr,
        },
    }
}

/// Writes a value of type `ty`.
pub(in crate::compile) fn store(ty: &Type, addr: Addr, src: Reg) -> MachInst {
    let src = Operand::Reg(src);
    match ty {
        Type::F32 => MachInst::MovssMR { addr, src },
        Type::F64 => MachInst::MovsdMR { addr, src },
        Type::V128 => MachInst::MovdquMR { addr, src },
        Type::V256 => MachInst::YmmStore { addr, src },
        _ => MachInst::MovMR {
            size: OpSize::from_int_type(ty),
            addr,
            src,
        },
    }
}

/// The frame address of user stack slot `slot_idx`, what `PseudoOp::StackAddr` names.
pub(in crate::compile) fn user_slot_addr(ctx: &LowerCtx, slot_idx: u32) -> Addr {
    slot_addr_in(ctx.frame, slot_idx)
}

/// The address of user stack slot `slot_idx` in `frame`.
pub(in crate::compile) fn slot_addr_in(frame: &FrameLayout, slot_idx: u32) -> Addr {
    let disp = frame.user_slots[slot_idx as usize];
    Addr::new(Some(frame.spill_base), None, 1, disp)
}

/// The address of spill slot `slot`, counted from 0.
///
/// `spill_offset` is negative from RBP and in a red-zone frame, and is not from
/// RSP otherwise.
pub(in crate::compile) fn spill_addr(frame_layout: &FrameLayout, slot: i32) -> Addr {
    Addr {
        base: Some(frame_layout.spill_base),
        index: None,
        scale: 1,
        disp: frame_layout.spill_offset + slot * 8,
    }
}

/// The move that writes `src` into frame slot `slot`, and the one that reads it
/// back.
///
/// The register file is the register's and the width is the slot's. Eight bytes
/// is what every value narrower than a cell is stored as -- the upper half of
/// the cell belongs to nobody and the consumer masks what it needs -- and a
/// sixteen-byte slot moves whole, through `movdqu`.
///
/// Both ends of a slot come from here so they cannot disagree. A `movsd` filling
/// a slot a `movdqu` empties reads eight bytes of whatever the frame held before
/// the function ran, and nothing downstream can see that: the displacement is
/// well-formed and the load is an ordinary load.
pub(in crate::compile) fn slot_store(
    frame_layout: &FrameLayout,
    slots: &SlotAllocator,
    slot: u32,
    src: Reg,
) -> MachInst {
    let addr = spill_addr(frame_layout, slot as i32);
    match slot_move_kind(slots, slot, src) {
        SlotMove::WideVector => MachInst::YmmStore {
            addr,
            src: Operand::Reg(src),
        },
        SlotMove::Vector => MachInst::MovdquMR {
            addr,
            src: Operand::Reg(src),
        },
        SlotMove::Xmm => MachInst::MovsdMR {
            addr,
            src: Operand::Reg(src),
        },
        SlotMove::Gpr => MachInst::MovMR {
            size: OpSize::S64,
            addr,
            src: Operand::Reg(src),
        },
    }
}

/// Reads a slot back. See [`slot_store`].
pub(in crate::compile) fn slot_load(
    frame_layout: &FrameLayout,
    slots: &SlotAllocator,
    slot: u32,
    dst: Reg,
) -> MachInst {
    let addr = spill_addr(frame_layout, slot as i32);
    match slot_move_kind(slots, slot, dst) {
        SlotMove::WideVector => MachInst::YmmLoad {
            dst: Operand::Reg(dst),
            addr,
        },
        SlotMove::Vector => MachInst::MovdquRM {
            dst: Operand::Reg(dst),
            addr,
        },
        SlotMove::Xmm => MachInst::MovsdRM {
            dst: Operand::Reg(dst),
            addr,
        },
        SlotMove::Gpr => MachInst::MovRM {
            size: OpSize::S64,
            dst: Operand::Reg(dst),
            addr,
        },
    }
}

enum SlotMove {
    Gpr,
    Xmm,
    Vector,
    WideVector,
}

fn slot_move_kind(slots: &SlotAllocator, slot: u32, reg: Reg) -> SlotMove {
    let wide = slots.bytes(slot).is_some_and(|b| b > CELL_BYTES);
    debug_assert!(
        !wide || reg.is_xmm(),
        "slot {slot} is {:?} bytes wide and {reg:?} is not an XMM register, so a move \
         through it carries half the value",
        slots.bytes(slot),
    );
    match (reg.is_xmm(), wide) {
        (true, true) if slots.bytes(slot) == Some(32) => SlotMove::WideVector,
        (true, true) => SlotMove::Vector,
        (true, false) => SlotMove::Xmm,
        (false, _) => SlotMove::Gpr,
    }
}
