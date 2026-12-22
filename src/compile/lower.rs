use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::condcode::CondCode;
use crate::ir::function::Function;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, SseOp};
use crate::regalloc::allocator::RegAllocResult;
use crate::regalloc::slots::{CELL_BYTES, SlotAllocator};
use crate::regalloc::spill::{
    is_spill_load, is_spill_store, is_xmm_spill_load, is_xmm_spill_store, spill_slot_of,
};
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{ArgLoc, FrameLayout};
use crate::x86::addr::Addr;
use crate::x86::inst::{MachInst, OpSize, Operand, SseBinary, SseShift};
use crate::x86::reg::{Reg, RegClass};

use super::{CompileError, IrLocation};

/// The frame address of user stack slot `slot_idx`, what `PseudoOp::StackAddr`
/// names: user slots sit after the allocator's spill slots, each rounded up to
/// 8-byte units.
pub(super) fn user_slot_addr(
    func: &Function,
    regalloc: &RegAllocResult,
    frame_layout: &crate::x86::FrameLayout,
    slot_idx: u32,
) -> Addr {
    let slot_unit_offset: u32 = func
        .stack_slots
        .iter()
        .take(slot_idx as usize)
        .map(|s| s.size.div_ceil(8))
        .sum();
    spill_addr(
        frame_layout,
        regalloc.spill_slots as i32 + slot_unit_offset as i32,
    )
}

/// Compute the memory address for spill slot `slot` (0-based) given the frame layout.
///
/// When `uses_frame_pointer` is true, spills are addressed as `[RBP + spill_offset + slot*8]`
/// (spill_offset is negative). When false, spills are `[RSP + spill_offset + slot*8]`
/// (spill_offset is non-negative for normal frames, negative for red-zone frames).
pub(super) fn spill_addr(frame_layout: &FrameLayout, slot: i32) -> Addr {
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
pub(super) fn slot_store(
    frame_layout: &FrameLayout,
    slots: &SlotAllocator,
    slot: u32,
    src: Reg,
) -> MachInst {
    let addr = spill_addr(frame_layout, slot as i32);
    match slot_move_kind(slots, slot, src) {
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

pub(super) fn slot_load(
    frame_layout: &FrameLayout,
    slots: &SlotAllocator,
    slot: u32,
    dst: Reg,
) -> MachInst {
    let addr = spill_addr(frame_layout, slot as i32);
    match slot_move_kind(slots, slot, dst) {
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
        (true, true) => SlotMove::Vector,
        (true, false) => SlotMove::Xmm,
        (false, _) => SlotMove::Gpr,
    }
}

fn get_dst(name: &str, dst_reg: Option<Reg>) -> Result<Reg, String> {
    dst_reg.ok_or_else(|| format!("{name}: no register for dst"))
}

fn get_op(name: &str, operand_regs: &[Option<Reg>], i: usize) -> Result<Reg, String> {
    operand_regs
        .get(i)
        .and_then(|r| *r)
        .ok_or_else(|| format!("{name}: no register for operand {i}"))
}

/// `dst = src_a OP src_b` in x86's two-address form, `mov dst, src_a; op dst,
/// src_b`, with the `mov` left out when the allocator gave `dst` `src_a`'s
/// register.
///
/// `dst == src_b` happens only for a `commutative` op, whose result the
/// allocator lets reuse whichever operand dies (`interference`): there `op dst,
/// src_a` is the whole of it. For any other op it means `src_b` is read after
/// the `mov` overwrote it, so `src_b` goes through R11 first.
fn lower_binary_alu(
    name: &str,
    commutative: bool,
    size: OpSize,
    dst_reg: Option<Reg>,
    operand_regs: &[Option<Reg>],
    mk: impl FnOnce(Operand, Operand) -> MachInst,
) -> Result<Vec<MachInst>, String> {
    let dst = get_dst(name, dst_reg)?;
    let src_a = get_op(name, operand_regs, 0)?;
    let src_b = get_op(name, operand_regs, 1)?;
    let mut insts = Vec::new();
    if dst == src_b && dst != src_a && commutative {
        insts.push(mk(Operand::Reg(dst), Operand::Reg(src_a)));
    } else if dst == src_b && dst != src_a {
        insts.push(MachInst::MovRR {
            size,
            dst: Operand::Reg(Reg::R11),
            src: Operand::Reg(src_b),
        });
        insts.push(MachInst::MovRR {
            size,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src_a),
        });
        insts.push(mk(Operand::Reg(dst), Operand::Reg(Reg::R11)));
    } else {
        if dst != src_a {
            insts.push(MachInst::MovRR {
                size,
                dst: Operand::Reg(dst),
                src: Operand::Reg(src_a),
            });
        }
        insts.push(mk(Operand::Reg(dst), Operand::Reg(src_b)));
    }
    Ok(insts)
}

fn lower_shift_cl(
    name: &str,
    size: OpSize,
    dst_reg: Option<Reg>,
    operand_regs: &[Option<Reg>],
    mk: impl FnOnce(Operand) -> MachInst,
) -> Result<Vec<MachInst>, String> {
    let dst = get_dst(name, dst_reg)?;
    let src_a = get_op(name, operand_regs, 0)?;
    let src_b = get_op(name, operand_regs, 1)?;
    let mut insts = Vec::new();
    // Move value to shift into dst if needed.
    if dst != src_a {
        insts.push(MachInst::MovRR {
            size,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src_a),
        });
    }
    // The shift count operand is pre-colored to RCX before register allocation
    // when possible. If the count VReg was already pre-colored to another register
    // (e.g., because it is a function parameter in RSI), emit a MOV to RCX now.
    // Use S64 to cleanly write the full register and avoid partial register writes,
    // even though only CL (low byte) is read by the shift instruction.
    if src_b != Reg::RCX {
        insts.push(MachInst::MovRR {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RCX),
            src: Operand::Reg(src_b),
        });
    }
    insts.push(mk(Operand::Reg(dst)));
    Ok(insts)
}

enum FpWidth {
    F32,
    F64,
}

/// The destructive two-operand form with a baked-in immediate: `op dst, imm`,
/// preceded by a `mov` when the allocator did not give the result the operand's
/// register. Shared by the immediate-form shifts and ALU ops, which differ only
/// in the width of the immediate they carry.
fn lower_dst_imm<I>(
    name: &str,
    size: OpSize,
    dst_reg: Option<Reg>,
    operand_regs: &[Option<Reg>],
    imm: I,
    make_inst: impl FnOnce(Operand, I) -> MachInst,
) -> Result<Vec<MachInst>, String> {
    let dst = get_dst(name, dst_reg)?;
    let src = get_op(name, operand_regs, 0)?;
    let mut insts = Vec::new();
    if dst != src {
        insts.push(MachInst::MovRR {
            size,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        });
    }
    insts.push(make_inst(Operand::Reg(dst), imm));
    Ok(insts)
}

/// A scalar SSE instruction that writes only the low lane of `dst` and keeps
/// the rest of its old contents, preceded by `pxor dst, dst` when `dst` is not
/// also what it reads.
///
/// `cvtsi2sd`, `cvtsi2ss`, `sqrtsd`, `sqrtss`, `cvtsd2ss` and `cvtss2sd` merge
/// their result into the destination, so they wait for whatever last wrote it
/// (Intel SDM vol. 2, each instruction's operation; `MachInst::uses` lists
/// `dst` for them). In a loop that is a dependence on the previous iteration's
/// value of the register: `float_convert`'s convert-multiply-add ran at 10.2
/// cycles an iteration with the temporary in a register it had written the
/// iteration before, against 3.7 where it happened not to. A zeroing idiom
/// breaks it at no execution cost, and is what gcc emits.
fn with_merge_broken(dst: Reg, src: Reg, inst: MachInst) -> Vec<MachInst> {
    if dst == src {
        return vec![inst];
    }
    vec![
        MachInst::PxorRR {
            dst: Operand::Reg(dst),
            src: Operand::Reg(dst),
        },
        inst,
    ]
}

fn lower_fp_binary(
    name: &str,
    dst_reg: Option<Reg>,
    operand_regs: &[Option<Reg>],
    mk: fn(Operand, Operand) -> MachInst,
    width: FpWidth,
) -> Result<Vec<MachInst>, String> {
    let dst = get_dst(name, dst_reg)?;
    let src_a = get_op(name, operand_regs, 0)?;
    let src_b = get_op(name, operand_regs, 1)?;
    let mut insts = Vec::new();
    if dst != src_a {
        let mov = match width {
            FpWidth::F32 => MachInst::MovssRR {
                dst: Operand::Reg(dst),
                src: Operand::Reg(src_a),
            },
            FpWidth::F64 => MachInst::MovsdRR {
                dst: Operand::Reg(dst),
                src: Operand::Reg(src_a),
            },
        };
        insts.push(mov);
    }
    insts.push(mk(Operand::Reg(dst), Operand::Reg(src_b)));
    Ok(insts)
}

/// The instructions for one SSE2 op.
///
/// A two-address op whose result did not get operand 0's register copies it in
/// first with `movaps`. The allocator lets the result share operand 1's
/// register only when the op commutes (`interference::build_interference_into`),
/// and then the operands are swapped; any other overlap with operand 1 would be
/// read after the copy overwrote it, so it is refused rather than emitted.
fn lower_sse(
    sse: &SseOp,
    dst_reg: Option<Reg>,
    operand_regs: &[Option<Reg>],
) -> Result<Vec<MachInst>, String> {
    let name = sse.name();
    let dst = get_dst(&name, dst_reg)?;
    let reg = Operand::Reg;
    let binary = match *sse {
        SseOp::Padd(l) => Some(SseBinary::Padd(l)),
        SseOp::Psub(l) => Some(SseBinary::Psub(l)),
        SseOp::Pmullw => Some(SseBinary::Pmullw),
        SseOp::Pand => Some(SseBinary::Pand),
        SseOp::Por => Some(SseBinary::Por),
        SseOp::Pxor => Some(SseBinary::Pxor),
        SseOp::Psadbw => Some(SseBinary::Psadbw),
        SseOp::Pmaddwd => Some(SseBinary::Pmaddwd),
        SseOp::Punpckh(l) => Some(SseBinary::Punpckh(l)),
        SseOp::Shufps(imm) => Some(SseBinary::Shufps(imm)),
        SseOp::Pmuludq => Some(SseBinary::Pmuludq),
        SseOp::Punpckl(l) => Some(SseBinary::Punpckl(l)),
        _ => None,
    };
    if let Some(op) = binary {
        let a = get_op(&name, operand_regs, 0)?;
        let b = get_op(&name, operand_regs, 1)?;
        let (a, b) = if dst == b && dst != a {
            if !sse.commutes() {
                return Err(format!(
                    "{name}: the result shares operand 1's register {b:?}, which the copy of \
                     operand 0 would overwrite before the instruction reads it"
                ));
            }
            (b, a)
        } else {
            (a, b)
        };
        let mut insts = Vec::new();
        if dst != a {
            insts.push(MachInst::MovapsRR {
                dst: reg(dst),
                src: reg(a),
            });
        }
        insts.push(MachInst::SseRR {
            op,
            dst: reg(dst),
            src: reg(b),
        });
        return Ok(insts);
    }
    let src = || get_op(&name, operand_regs, 0);
    Ok(match *sse {
        SseOp::Const(bits) => vec![MachInst::MovdquConst {
            dst: reg(dst),
            bits,
        }],
        SseOp::PsllI(lanes, imm) | SseOp::PsrlI(lanes, imm) | SseOp::PsraI(lanes, imm) => {
            let op = match sse {
                SseOp::PsllI(..) => SseShift::Left,
                SseOp::PsrlI(..) => SseShift::RightLogical,
                _ => SseShift::RightArith,
            };
            let a = src()?;
            let mut insts = Vec::new();
            if dst != a {
                insts.push(MachInst::MovapsRR {
                    dst: reg(dst),
                    src: reg(a),
                });
            }
            insts.push(MachInst::SseShiftI {
                op,
                lanes,
                dst: reg(dst),
                imm,
            });
            insts
        }
        SseOp::Pshufd(imm) => vec![MachInst::Pshufd {
            dst: reg(dst),
            src: reg(src()?),
            imm,
        }],
        SseOp::FromGpr(Lanes::I64x2) => vec![MachInst::MovqToXmm {
            dst: reg(dst),
            src: reg(src()?),
        }],
        SseOp::FromGpr(_) => vec![MachInst::MovdToXmm {
            dst: reg(dst),
            src: reg(src()?),
        }],
        SseOp::ToGpr(Lanes::I64x2) => vec![MachInst::MovqFromXmm {
            dst: reg(dst),
            src: reg(src()?),
        }],
        SseOp::ToGpr(_) => vec![MachInst::MovdFromXmm {
            dst: reg(dst),
            src: reg(src()?),
        }],
        SseOp::Padd(_)
        | SseOp::Psub(_)
        | SseOp::Pmullw
        | SseOp::Pand
        | SseOp::Por
        | SseOp::Pxor
        | SseOp::Psadbw
        | SseOp::Pmaddwd
        | SseOp::Punpckl(_)
        | SseOp::Punpckh(_)
        | SseOp::Shufps(_)
        | SseOp::Pmuludq => unreachable!("handled as a binary op above"),
    })
}

/// Convert a single Op to a sequence of MachInsts.
///
/// `dst_vreg` is the VReg being defined; `dst_reg` is the physical reg (if allocated).
/// `size` is the operand size derived from the result type of this operation.
/// `div_dst_vregs` is the set of VRegs defined by X86Idiv/X86Div instructions,
/// used to detect division Proj1 nodes.
fn lower_op(
    op: &Op,
    dst_vreg: VReg,
    dst_reg: Option<Reg>,
    operand_vregs: &[VReg],
    operand_regs: &[Option<Reg>],
    size: OpSize,
    div_dst_vregs: &BTreeSet<VReg>,
) -> Result<Vec<MachInst>, String> {
    let _ = dst_vreg; // used for context in errors
    match op {
        Op::Pure(PureOp::Iconst(val, ty)) => {
            let dst = dst_reg.ok_or_else(|| "Iconst: no register for dst".to_string())?;
            Ok(vec![MachInst::MovRI {
                size: OpSize::from_int_type(ty),
                dst: Operand::Reg(dst),
                imm: *val,
            }])
        }

        // Param nodes represent function parameters. Their value is already in
        // the ABI argument register (via pre-coloring), so no instruction is needed.
        // The lower_insts_with_ret function skips these VRegs, but as a safety net,
        // emit nothing here too.
        Op::Pure(PureOp::Param(_, _)) => Ok(vec![]),

        // BlockParam nodes represent block parameters (SSA phi inputs).
        // Their value arrives from predecessor blocks; no instruction is needed here.
        Op::Pure(PureOp::BlockParam(_, _, _)) => Ok(vec![]),

        // X86Add produces a Pair (result + flags); Proj0 extracts the value.
        // We emit: mov dst, src_a; add dst, src_b
        Op::Mach(MachOp::X86Add) => {
            lower_binary_alu("X86Add", true, size, dst_reg, operand_regs, |dst, src| {
                MachInst::AddRR { size, dst, src }
            })
        }
        Op::Mach(MachOp::X86Sub) => {
            lower_binary_alu("X86Sub", false, size, dst_reg, operand_regs, |dst, src| {
                MachInst::SubRR { size, dst, src }
            })
        }
        Op::Mach(MachOp::X86And) => {
            lower_binary_alu("X86And", true, size, dst_reg, operand_regs, |dst, src| {
                MachInst::AndRR { size, dst, src }
            })
        }
        Op::Mach(MachOp::X86Or) => {
            lower_binary_alu("X86Or", true, size, dst_reg, operand_regs, |dst, src| {
                MachInst::OrRR { size, dst, src }
            })
        }
        Op::Mach(MachOp::X86Xor) => {
            lower_binary_alu("X86Xor", true, size, dst_reg, operand_regs, |dst, src| {
                MachInst::XorRR { size, dst, src }
            })
        }
        // Variable shifts use CL (RCX). The shift count VReg is pre-colored to RCX
        // before register allocation, so src_b is guaranteed to be RCX here.
        Op::Mach(MachOp::X86Shl) => lower_shift_cl("X86Shl", size, dst_reg, operand_regs, |dst| {
            MachInst::ShlRCL { size, dst }
        }),
        Op::Mach(MachOp::X86Shr) => lower_shift_cl("X86Shr", size, dst_reg, operand_regs, |dst| {
            MachInst::ShrRCL { size, dst }
        }),
        Op::Mach(MachOp::X86Sar) => lower_shift_cl("X86Sar", size, dst_reg, operand_regs, |dst| {
            MachInst::SarRCL { size, dst }
        }),

        // Immediate-form ALU: the constant is in the instruction, so neither a
        // register nor the `mov` that would fill it is needed.
        Op::Mach(MachOp::X86AddI(imm)) => {
            lower_dst_imm("X86AddI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::AddRI { size, dst, imm }
            })
        }
        Op::Mach(MachOp::X86SubI(imm)) => {
            lower_dst_imm("X86SubI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::SubRI { size, dst, imm }
            })
        }
        // The one immediate form that is not two-address: `imul dst, src, imm`
        // reads its operand and writes a different register, so there is no
        // `mov dst, src` to emit first. x86 has no byte `imul`; widen S8 to S32
        // as the register form does, where the low byte of the result is what an
        // 8-bit multiply would have produced.
        Op::Mach(MachOp::X86ImulI(imm)) => {
            let dst = dst_reg.ok_or_else(|| "X86ImulI: no register for dst".to_string())?;
            let src = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86ImulI: no register for operand 0".to_string())?;
            let imul_size = if size == OpSize::S8 {
                OpSize::S32
            } else {
                size
            };
            Ok(vec![MachInst::Imul3RRI {
                size: imul_size,
                dst: Operand::Reg(dst),
                src: Operand::Reg(src),
                imm: *imm,
            }])
        }
        Op::Mach(MachOp::X86AndI(imm)) => {
            lower_dst_imm("X86AndI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::AndRI { size, dst, imm }
            })
        }
        Op::Mach(MachOp::X86OrI(imm)) => {
            lower_dst_imm("X86OrI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::OrRI { size, dst, imm }
            })
        }
        Op::Mach(MachOp::X86XorI(imm)) => {
            lower_dst_imm("X86XorI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::XorRI { size, dst, imm }
            })
        }

        // Immediate-form shifts: no CL constraint, emit mov+shift directly.
        Op::Mach(MachOp::X86ShlImm(imm)) => lower_dst_imm(
            "X86ShlImm",
            size,
            dst_reg,
            operand_regs,
            *imm,
            |dst, imm| MachInst::ShlRI { size, dst, imm },
        ),
        Op::Mach(MachOp::X86ShrImm(imm)) => lower_dst_imm(
            "X86ShrImm",
            size,
            dst_reg,
            operand_regs,
            *imm,
            |dst, imm| MachInst::ShrRI { size, dst, imm },
        ),
        Op::Mach(MachOp::X86SarImm(imm)) => lower_dst_imm(
            "X86SarImm",
            size,
            dst_reg,
            operand_regs,
            *imm,
            |dst, imm| MachInst::SarRI { size, dst, imm },
        ),
        Op::Mach(MachOp::X86Neg) => {
            lower_dst_imm("X86Neg", size, dst_reg, operand_regs, (), |dst, ()| {
                MachInst::Neg { size, dst }
            })
        }
        Op::Mach(MachOp::X86RolImm(imm)) => lower_dst_imm(
            "X86RolImm",
            size,
            dst_reg,
            operand_regs,
            *imm,
            |dst, imm| MachInst::RolRI { size, dst, imm },
        ),
        Op::Mach(MachOp::X86ShldImm(imm)) => {
            let imm = *imm;
            lower_binary_alu(
                "X86ShldImm",
                false,
                size,
                dst_reg,
                operand_regs,
                |dst, src| MachInst::ShldRRI {
                    size,
                    dst,
                    src,
                    imm,
                },
            )
        }

        Op::Mach(MachOp::X86Bts) => {
            lower_binary_alu("X86Bts", false, size, dst_reg, operand_regs, |dst, src| {
                MachInst::BtsRR { size, dst, src }
            })
        }
        Op::Mach(MachOp::X86Btr) => {
            lower_binary_alu("X86Btr", false, size, dst_reg, operand_regs, |dst, src| {
                MachInst::BtrRR { size, dst, src }
            })
        }
        Op::Mach(MachOp::X86Btc) => {
            lower_binary_alu("X86Btc", false, size, dst_reg, operand_regs, |dst, src| {
                MachInst::BtcRR { size, dst, src }
            })
        }
        Op::Mach(MachOp::X86BtsI(imm)) => {
            lower_dst_imm("X86BtsI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::BtsRI { size, dst, imm }
            })
        }
        Op::Mach(MachOp::X86BtrI(imm)) => {
            lower_dst_imm("X86BtrI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::BtrRI { size, dst, imm }
            })
        }
        Op::Mach(MachOp::X86BtcI(imm)) => {
            lower_dst_imm("X86BtcI", size, dst_reg, operand_regs, *imm, |dst, imm| {
                MachInst::BtcRI { size, dst, imm }
            })
        }

        // X86CmpI is handled in the caller (where vreg_types is available) so
        // the OpSize is derived from the operand width, not the Flags dst.
        Op::Mach(MachOp::X86CmpI { .. }) => unreachable!("X86CmpI handled in lower_block_pure_ops"),

        Op::Mach(MachOp::X86Idiv(ty)) => {
            // The width comes from the op, not from `vreg_types`: that map is
            // built before the splitter runs, so a reload or a re-emitted copy has
            // no entry and `result_size` falls back to 64 bits. A 64-bit idiv whose
            // divisor is a negative 32-bit constant, materialized by `mov ecx,imm32`
            // and so zero-extended, divides by 4294967293 instead of -3.
            let size = OpSize::from_int_type(ty);
            // Pre-coloring ensures dividend is in RAX.
            // Emit the appropriate sign-extension and idiv for the operand size.
            let divisor = get_op("X86Idiv", operand_regs, 1)?;
            debug_assert!(
                divisor != Reg::RAX && divisor != Reg::RDX,
                "X86Idiv: divisor should not be in RAX/RDX after pre-coloring"
            );
            let dividend = get_op("X86Idiv", operand_regs, 0)?;
            let mut insts = Vec::new();
            if dividend != Reg::RAX {
                insts.push(MachInst::MovRR {
                    size,
                    dst: Operand::Reg(Reg::RAX),
                    src: Operand::Reg(dividend),
                });
            }
            // Emit the correct sign-extension for each width.
            match size {
                OpSize::S64 => insts.push(MachInst::Cqo),
                OpSize::S32 => insts.push(MachInst::Cdq),
                OpSize::S16 => insts.push(MachInst::Cwd),
                OpSize::S8 => insts.push(MachInst::Cbw),
            }
            if divisor == Reg::RAX || divisor == Reg::RDX {
                debug_assert!(false, "X86Idiv: divisor in RAX/RDX — pre-coloring failure");
                insts.push(MachInst::MovRR {
                    size,
                    dst: Operand::Reg(Reg::R11),
                    src: Operand::Reg(divisor),
                });
                insts.push(MachInst::Idiv {
                    size,
                    src: Operand::Reg(Reg::R11),
                });
            } else {
                insts.push(MachInst::Idiv {
                    size,
                    src: Operand::Reg(divisor),
                });
            }
            Ok(insts)
        }

        Op::Mach(MachOp::X86Div(ty)) => {
            // Width from the op, for the reason given on `X86Idiv`.
            let size = OpSize::from_int_type(ty);
            // Pre-coloring ensures dividend is in RAX.
            // Emit xor rdx,rdx (zero-extend) and div for the operand size.
            // For S8, unsigned division operates on AX, so zero-extend AL into AH.
            let divisor = get_op("X86Div", operand_regs, 1)?;
            debug_assert!(
                divisor != Reg::RAX && divisor != Reg::RDX,
                "X86Div: divisor should not be in RAX/RDX after pre-coloring"
            );
            let dividend = get_op("X86Div", operand_regs, 0)?;
            let mut insts = Vec::new();
            if dividend != Reg::RAX {
                insts.push(MachInst::MovRR {
                    size,
                    dst: Operand::Reg(Reg::RAX),
                    src: Operand::Reg(dividend),
                });
            }
            if size == OpSize::S8 {
                // For 8-bit unsigned division: zero-extend AL to AX via MOVZX.
                insts.push(MachInst::MovzxBR {
                    dst: Operand::Reg(Reg::RAX),
                    src: Operand::Reg(Reg::RAX),
                });
            } else {
                insts.push(MachInst::XorRR {
                    size: OpSize::S64,
                    dst: Operand::Reg(Reg::RDX),
                    src: Operand::Reg(Reg::RDX),
                });
            }
            if divisor == Reg::RAX || divisor == Reg::RDX {
                debug_assert!(false, "X86Div: divisor in RAX/RDX — pre-coloring failure");
                insts.push(MachInst::MovRR {
                    size,
                    dst: Operand::Reg(Reg::R11),
                    src: Operand::Reg(divisor),
                });
                insts.push(MachInst::Div {
                    size,
                    src: Operand::Reg(Reg::R11),
                });
            } else {
                insts.push(MachInst::Div {
                    size,
                    src: Operand::Reg(divisor),
                });
            }
            Ok(insts)
        }

        Op::Mach(MachOp::X86Imul3) => {
            let dst = dst_reg.ok_or_else(|| "X86Imul3: no register for dst".to_string())?;
            let src_a = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Imul3: no register for operand 0".to_string())?;
            let src_b = operand_regs
                .get(1)
                .and_then(|r| *r)
                .ok_or_else(|| "X86Imul3: no register for operand 1".to_string())?;
            // For X86Imul3 without an immediate, fall back to Imul2RR.
            // x86 IMUL has no byte form; widen S8 to S32. The low byte of
            // the result is correct for 8-bit multiplication (overflow wraps).
            let imul_size = if size == OpSize::S8 {
                OpSize::S32
            } else {
                size
            };
            let mut insts = Vec::new();
            if dst != src_a {
                insts.push(MachInst::MovRR {
                    size: imul_size,
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src_a),
                });
            }
            insts.push(MachInst::Imul2RR {
                size: imul_size,
                dst: Operand::Reg(dst),
                src: Operand::Reg(src_b),
            });
            Ok(insts)
        }

        Op::Mach(MachOp::X86Cmov(cc)) => {
            let dst = dst_reg.ok_or_else(|| "X86Cmov: no register for dst".to_string())?;
            // operands: [flags_vreg, true_vreg, false_vreg]
            // flags come from a comparison; Cmov selects between true and false.
            if operand_regs.len() < 3 {
                return Err("X86Cmov requires 3 operands".into());
            }
            let true_reg = operand_regs[1]
                .ok_or_else(|| "X86Cmov: no register for true operand".to_string())?;
            let false_reg = operand_regs[2]
                .ok_or_else(|| "X86Cmov: no register for false operand".to_string())?;

            let mut insts = Vec::new();
            // x86 CMOV has no byte form; widen S8 to S32.
            let cmov_size = if size == OpSize::S8 {
                OpSize::S32
            } else {
                size
            };
            match cc {
                CondCode::OrdEq | CondCode::UnordNe => {
                    // Don't use true_reg/false_reg (they may be XMM due to regalloc
                    // classifying the Fcmp flags VReg as XMM). Instead, compute the
                    // result using setcc into dst directly, ignoring the Select operands.
                    // The Select pattern was (flags, iconst(1), iconst(0)), so the result
                    // is 0 or 1 which the setcc produces directly.
                    if *cc == CondCode::OrdEq {
                        // sete dst; setnp R11; and dst, R11
                        insts.push(MachInst::Setcc {
                            cc: CondCode::Eq,
                            dst: Operand::Reg(dst),
                        });
                        insts.push(MachInst::Setcc {
                            cc: CondCode::NotParity,
                            dst: Operand::Reg(Reg::R11),
                        });
                        insts.push(MachInst::AndRR {
                            size: OpSize::S8,
                            dst: Operand::Reg(dst),
                            src: Operand::Reg(Reg::R11),
                        });
                    } else {
                        // setne dst; setp R11; or dst, R11
                        insts.push(MachInst::Setcc {
                            cc: CondCode::Ne,
                            dst: Operand::Reg(dst),
                        });
                        insts.push(MachInst::Setcc {
                            cc: CondCode::Parity,
                            dst: Operand::Reg(Reg::R11),
                        });
                        insts.push(MachInst::OrRR {
                            size: OpSize::S8,
                            dst: Operand::Reg(dst),
                            src: Operand::Reg(Reg::R11),
                        });
                    }
                    // Zero-extend to full register width (setcc only sets low byte).
                    insts.push(MachInst::MovzxBR {
                        dst: Operand::Reg(dst),
                        src: Operand::Reg(dst),
                    });
                }
                _ => {
                    // Start with one value in dst and move the other over it: the
                    // false one, unless dst is already the true one's register.
                    let (cc, start, over) = if dst == true_reg {
                        (cc.negated(), true_reg, false_reg)
                    } else {
                        (*cc, false_reg, true_reg)
                    };
                    if dst != start {
                        insts.push(MachInst::MovRR {
                            size,
                            dst: Operand::Reg(dst),
                            src: Operand::Reg(start),
                        });
                    }
                    insts.push(MachInst::Cmov {
                        size: cmov_size,
                        cc,
                        dst: Operand::Reg(dst),
                        src: Operand::Reg(over),
                    });
                }
            }
            Ok(insts)
        }

        Op::Mach(MachOp::X86Setcc(cc)) => {
            let dst = dst_reg.ok_or_else(|| "X86Setcc: no register for dst".to_string())?;
            match cc {
                CondCode::OrdEq => {
                    // sete + setnp + and
                    // Use R11 as scratch (caller-saved, not allocatable)
                    Ok(vec![
                        MachInst::Setcc {
                            cc: CondCode::Eq,
                            dst: Operand::Reg(dst),
                        },
                        MachInst::Setcc {
                            cc: CondCode::NotParity,
                            dst: Operand::Reg(Reg::R11),
                        },
                        MachInst::AndRR {
                            size: OpSize::S8,
                            dst: Operand::Reg(dst),
                            src: Operand::Reg(Reg::R11),
                        },
                    ])
                }
                CondCode::UnordNe => {
                    // setne + setp + or
                    Ok(vec![
                        MachInst::Setcc {
                            cc: CondCode::Ne,
                            dst: Operand::Reg(dst),
                        },
                        MachInst::Setcc {
                            cc: CondCode::Parity,
                            dst: Operand::Reg(Reg::R11),
                        },
                        MachInst::OrRR {
                            size: OpSize::S8,
                            dst: Operand::Reg(dst),
                            src: Operand::Reg(Reg::R11),
                        },
                    ])
                }
                _ => Ok(vec![MachInst::Setcc {
                    cc: *cc,
                    dst: Operand::Reg(dst),
                }]),
            }
        }

        Op::Mach(MachOp::X86SbbSelf(ty)) => {
            let dst = dst_reg.ok_or_else(|| "X86SbbSelf: no register for dst".to_string())?;
            Ok(vec![MachInst::SbbSelf {
                size: OpSize::from_int_type(ty),
                dst: Operand::Reg(dst),
            }])
        }

        Op::Mach(MachOp::X86Lea2) => {
            let dst = dst_reg.ok_or_else(|| "X86Lea2: no register for dst".to_string())?;
            let base = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Lea2: no register for base".to_string())?;
            let idx = operand_regs
                .get(1)
                .and_then(|r| *r)
                .ok_or_else(|| "X86Lea2: no register for index".to_string())?;
            Ok(vec![MachInst::Lea {
                size,
                dst: Operand::Reg(dst),
                addr: Addr {
                    base: Some(base),
                    index: Some(idx),
                    scale: 1,
                    disp: 0,
                },
            }])
        }

        Op::Mach(MachOp::X86Lea3 { scale }) => {
            let dst = dst_reg.ok_or_else(|| "X86Lea3: no register for dst".to_string())?;
            let base = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Lea3: no register for base".to_string())?;
            let idx = operand_regs
                .get(1)
                .and_then(|r| *r)
                .ok_or_else(|| "X86Lea3: no register for index".to_string())?;
            Ok(vec![MachInst::Lea {
                size,
                dst: Operand::Reg(dst),
                addr: Addr {
                    base: Some(base),
                    index: Some(idx),
                    scale: *scale,
                    disp: 0,
                },
            }])
        }

        Op::Mach(MachOp::X86Lea4 { scale, disp }) => {
            let dst = dst_reg.ok_or_else(|| "X86Lea4: no register for dst".to_string())?;
            let base = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Lea4: no register for base".to_string())?;
            let idx_reg = operand_regs.get(1).and_then(|r| *r);
            Ok(vec![MachInst::Lea {
                size,
                dst: Operand::Reg(dst),
                addr: Addr {
                    base: Some(base),
                    index: idx_reg,
                    scale: *scale,
                    disp: *disp,
                },
            }])
        }

        Op::Pure(PureOp::Addr { scale, disp }) => {
            // Addr nodes are "free" in the cost model and get folded into loads/stores.
            // When extracted standalone (e.g., as a root), emit a LEA.
            let dst = dst_reg.ok_or_else(|| "Addr: no register for dst".to_string())?;
            let base = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "Addr: no register for base".to_string())?;
            let idx_reg = operand_regs.get(1).and_then(|r| *r);
            Ok(vec![MachInst::Lea {
                size,
                dst: Operand::Reg(dst),
                addr: Addr {
                    base: Some(base),
                    index: idx_reg,
                    scale: *scale,
                    disp: *disp,
                },
            }])
        }

        // Projections: Proj0 and Proj1 extract values from Pairs.
        Op::Pure(PureOp::Proj0) => {
            let is_div_proj0 = operand_vregs
                .first()
                .map(|v| div_dst_vregs.contains(v))
                .unwrap_or(false);
            if is_div_proj0 {
                // For X86Idiv/X86Div Proj0: quotient lives in RAX after IDIV/DIV.
                // The pair VReg register is irrelevant; emit mov dst, rax if dst != rax.
                if let Some(dst) = dst_reg
                    && dst != Reg::RAX
                {
                    return Ok(vec![MachInst::MovRR {
                        size,
                        dst: Operand::Reg(dst),
                        src: Operand::Reg(Reg::RAX),
                    }]);
                }
                Ok(vec![])
            } else {
                // For X86Add/X86Sub etc. Proj0: the pair VReg holds the result.
                // Proj0 is a register copy if src and dst differ.
                if let (Some(dst), Some(Some(src))) = (dst_reg, operand_regs.first()) {
                    if dst == *src {
                        Ok(vec![]) // No-op: dst and src are the same register.
                    } else {
                        Ok(vec![MachInst::MovRR {
                            size,
                            dst: Operand::Reg(dst),
                            src: Operand::Reg(*src),
                        }])
                    }
                } else {
                    // Proj0 with no dst register: flags projection that's unused.
                    Ok(vec![])
                }
            }
        }

        Op::Pure(PureOp::Proj1) => {
            // For Proj1-of-flags (X86Sub/X86Add etc.): flags live in the CPU flags
            // register, not in a GPR. No MachInst needed.
            //
            // For Proj1-of-division (X86Idiv/X86Div): the remainder lives in RDX
            // after the idiv instruction. Emit mov dst, rdx if dst != rdx.
            // For I8: remainder is in AH. Shift AH into AL via shr ax, 8.
            let is_div_proj1 = operand_vregs
                .first()
                .map(|v| div_dst_vregs.contains(v))
                .unwrap_or(false);
            if is_div_proj1 {
                if size == OpSize::S8 {
                    // I8 remainder: AH contains the result. Shift AX right by 8
                    // to move AH into AL, then optionally copy to dst.
                    //
                    // WARNING: This ShrRI clobbers AL (the quotient from Proj0).
                    // Correctness relies on the scheduler ordering all Proj0 uses
                    // (the quotient in AL) before this Proj1 extraction. If Proj0
                    // is consumed after this point, the value will be corrupted.
                    let mut insts = vec![MachInst::ShrRI {
                        size: OpSize::S16,
                        dst: Operand::Reg(Reg::RAX),
                        imm: 8,
                    }];
                    if let Some(dst) = dst_reg
                        && dst != Reg::RAX
                    {
                        insts.push(MachInst::MovRR {
                            size,
                            dst: Operand::Reg(dst),
                            src: Operand::Reg(Reg::RAX),
                        });
                    }
                    return Ok(insts);
                }
                if let Some(dst) = dst_reg
                    && dst != Reg::RDX
                {
                    return Ok(vec![MachInst::MovRR {
                        size,
                        dst: Operand::Reg(dst),
                        src: Operand::Reg(Reg::RDX),
                    }]);
                }
            }
            Ok(vec![])
        }

        // LoadResult nodes are skipped by lower_block_pure_ops; if reached here,
        // that's a bug in the pipeline.
        Op::Pseudo(PseudoOp::LoadResult(_, _)) => unreachable!(
            "LoadResult must be skipped by lower_block_pure_ops, not passed to lower_op"
        ),

        // CallResult nodes are skipped by lower_block_pure_ops; if reached here,
        // that's a bug in the pipeline.
        Op::Pseudo(PseudoOp::CallResult(_, _)) => unreachable!(
            "CallResult must be skipped by lower_block_pure_ops, not passed to lower_op"
        ),

        // ── x86 FP machine ops ────────────────────────────────────────────────
        Op::Mach(MachOp::X86Addsd) => lower_fp_binary(
            "X86Addsd",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::AddsdRR { dst, src },
            FpWidth::F64,
        ),
        Op::Mach(MachOp::X86Subsd) => lower_fp_binary(
            "X86Subsd",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::SubsdRR { dst, src },
            FpWidth::F64,
        ),
        Op::Mach(MachOp::X86Mulsd) => lower_fp_binary(
            "X86Mulsd",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::MulsdRR { dst, src },
            FpWidth::F64,
        ),
        Op::Mach(MachOp::X86Divsd) => lower_fp_binary(
            "X86Divsd",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::DivsdRR { dst, src },
            FpWidth::F64,
        ),
        Op::Mach(MachOp::X86Sse(sse)) => lower_sse(sse, dst_reg, operand_regs),
        Op::Mach(MachOp::X86Sqrtsd) => {
            let dst = get_dst("X86Sqrtsd", dst_reg)?;
            let src = get_op("X86Sqrtsd", operand_regs, 0)?;
            Ok(with_merge_broken(
                dst,
                src,
                MachInst::SqrtsdRR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
            ))
        }

        // ── x86 F32 machine ops ───────────────────────────────────────────────
        Op::Mach(MachOp::X86Addss) => lower_fp_binary(
            "X86Addss",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::AddssRR { dst, src },
            FpWidth::F32,
        ),
        Op::Mach(MachOp::X86Subss) => lower_fp_binary(
            "X86Subss",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::SubssRR { dst, src },
            FpWidth::F32,
        ),
        Op::Mach(MachOp::X86Mulss) => lower_fp_binary(
            "X86Mulss",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::MulssRR { dst, src },
            FpWidth::F32,
        ),
        Op::Mach(MachOp::X86Divss) => lower_fp_binary(
            "X86Divss",
            dst_reg,
            operand_regs,
            |dst, src| MachInst::DivssRR { dst, src },
            FpWidth::F32,
        ),
        Op::Mach(MachOp::X86Sqrtss) => {
            let dst = get_dst("X86Sqrtss", dst_reg)?;
            let src = get_op("X86Sqrtss", operand_regs, 0)?;
            Ok(with_merge_broken(
                dst,
                src,
                MachInst::SqrtssRR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
            ))
        }

        // Fconst: load FP constant bits into a scratch GPR (R11), then move to XMM.
        // R11 is caller-saved and not used by regalloc for any persistent value.
        Op::Pure(PureOp::Fconst(bits, _ty)) => {
            let dst = dst_reg.ok_or_else(|| "Fconst: no register for dst".to_string())?;
            Ok(vec![
                MachInst::MovRI {
                    size: OpSize::S64,
                    dst: Operand::Reg(Reg::R11),
                    imm: *bits as i64,
                },
                MachInst::MovqToXmm {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(Reg::R11),
                },
            ])
        }

        // Generic IR must have been lowered by the e-graph's isel phases. One
        // arm for the whole type: this and `cost.rs`'s infinite price used to be
        // two hand-written lists of the same 30 variants, which had already
        // drifted over `Fcmp`. `Fcmp(OrdEq)` and `Fcmp(UnordNe)` never arrive
        // here -- `lower_block_pure_ops` lowers them directly to ucomisd/ucomiss
        // before this match runs.
        Op::Pure(_) => Err(format!(
            "unlowered op {op:?}: generic IR must be lowered by isel phases before lowering"
        )),
        Op::Mach(MachOp::X86Movsx { from, to: _ }) => {
            let dst = dst_reg.ok_or_else(|| "X86Movsx: no register for dst".to_string())?;
            let src = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Movsx: no register for src".to_string())?;
            let inst = match from {
                Type::I8 => MachInst::MovsxBR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
                Type::I16 => MachInst::MovsxWR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
                Type::I32 => MachInst::MovsxDR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
                other => {
                    return Err(format!("X86Movsx: unsupported source type {other:?}"));
                }
            };
            Ok(vec![inst])
        }

        Op::Mach(MachOp::X86Movzx { from, to: _ }) => {
            let dst = dst_reg.ok_or_else(|| "X86Movzx: no register for dst".to_string())?;
            let src = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Movzx: no register for src".to_string())?;
            let inst = match from {
                Type::I8 => MachInst::MovzxBR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
                Type::I16 => MachInst::MovzxWR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
                // A 32-bit `mov` clears the destination's upper half, and it is
                // emitted even onto its own register: `mov eax, eax` is the
                // zero extension, not a no-op. An `I32` value's register does
                // not have a zero upper half -- `X86Trunc` leaves the 64-bit
                // value it narrowed in place, and SysV leaves the upper half of
                // an `int` argument or return value undefined.
                Type::I32 => MachInst::MovRR {
                    size: OpSize::S32,
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
                other => {
                    return Err(format!("X86Movzx: unsupported source type {other:?}"));
                }
            };
            Ok(vec![inst])
        }

        Op::Mach(MachOp::X86Trunc { .. }) => {
            // Truncation is free on x86-64: upper bits are simply ignored.
            // Use S64 for the register copy since it's always valid and
            // truncation doesn't need to clear upper bits.
            let dst = dst_reg.ok_or_else(|| "X86Trunc: no register for dst".to_string())?;
            let src = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Trunc: no register for src".to_string())?;
            if dst == src {
                Ok(vec![])
            } else {
                Ok(vec![MachInst::MovRR {
                    size: OpSize::S64,
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                }])
            }
        }

        Op::Mach(MachOp::X86Bitcast { from, to }) => {
            let dst = dst_reg.ok_or_else(|| "X86Bitcast: no register for dst".to_string())?;
            let src = operand_regs
                .first()
                .and_then(|r| *r)
                .ok_or_else(|| "X86Bitcast: no register for src".to_string())?;
            // Which register file each side is in, not whether either is a
            // float: `movq` is how a value crosses, and a vector crosses the
            // same way -- it is what puts the low eight bytes of a broadcast
            // in place.
            let int_to_float = from.is_integer() && to.reg_class() == RegClass::XMM;
            let float_to_int = from.reg_class() == RegClass::XMM && to.is_integer();
            if int_to_float {
                // MOVQ xmm, gpr
                Ok(vec![MachInst::MovqToXmm {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                }])
            } else if float_to_int {
                // MOVQ gpr, xmm
                Ok(vec![MachInst::MovqFromXmm {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                }])
            } else if dst == src {
                Ok(vec![])
            } else {
                // Same class (int->int or float->float): register copy.
                if from.is_integer() {
                    Ok(vec![MachInst::MovRR {
                        size,
                        dst: Operand::Reg(dst),
                        src: Operand::Reg(src),
                    }])
                } else {
                    Ok(vec![MachInst::MovsdRR {
                        dst: Operand::Reg(dst),
                        src: Operand::Reg(src),
                    }])
                }
            }
        }

        Op::Pseudo(PseudoOp::GlobalAddr(name)) => {
            let dst = dst_reg.ok_or_else(|| "GlobalAddr: no register for dst".to_string())?;
            Ok(vec![MachInst::LeaRipRelative {
                dst: Operand::Reg(dst),
                symbol: name.clone(),
            }])
        }

        // x86 FP conversion ops
        Op::Mach(MachOp::X86Cvtsi2sd(src_ty)) => {
            let dst = get_dst("X86Cvtsi2sd", dst_reg)?;
            let src = get_op("X86Cvtsi2sd", operand_regs, 0)?;
            Ok(with_merge_broken(
                dst,
                src,
                MachInst::Cvtsi2sdRR {
                    size: OpSize::from_int_type(src_ty),
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
            ))
        }
        Op::Mach(MachOp::X86Cvtsi2ss(src_ty)) => {
            let dst = get_dst("X86Cvtsi2ss", dst_reg)?;
            let src = get_op("X86Cvtsi2ss", operand_regs, 0)?;
            Ok(with_merge_broken(
                dst,
                src,
                MachInst::Cvtsi2ssRR {
                    size: OpSize::from_int_type(src_ty),
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
            ))
        }
        Op::Mach(MachOp::X86Cvttsd2si(_)) => {
            let dst = get_dst("X86Cvttsd2si", dst_reg)?;
            let src = get_op("X86Cvttsd2si", operand_regs, 0)?;
            Ok(vec![MachInst::Cvttsd2siRR {
                dst: Operand::Reg(dst),
                src: Operand::Reg(src),
            }])
        }
        Op::Mach(MachOp::X86Cvttss2si(_)) => {
            let dst = get_dst("X86Cvttss2si", dst_reg)?;
            let src = get_op("X86Cvttss2si", operand_regs, 0)?;
            Ok(vec![MachInst::Cvttss2siRR {
                dst: Operand::Reg(dst),
                src: Operand::Reg(src),
            }])
        }
        Op::Mach(MachOp::X86Cvtsd2ss) => {
            let dst = get_dst("X86Cvtsd2ss", dst_reg)?;
            let src = get_op("X86Cvtsd2ss", operand_regs, 0)?;
            Ok(with_merge_broken(
                dst,
                src,
                MachInst::Cvtsd2ssRR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
            ))
        }
        Op::Mach(MachOp::X86Cvtss2sd) => {
            let dst = get_dst("X86Cvtss2sd", dst_reg)?;
            let src = get_op("X86Cvtss2sd", operand_regs, 0)?;
            Ok(with_merge_broken(
                dst,
                src,
                MachInst::Cvtss2sdRR {
                    dst: Operand::Reg(dst),
                    src: Operand::Reg(src),
                },
            ))
        }

        // x86 FP comparison ops. The composite-code forms emit the same
        // instruction: the code they carry is read by whatever consumes the flags
        // (`X86Setcc`, or the branch), and rides on the node only so hashconsing
        // keeps two comparisons of one pair in separate classes.
        Op::Mach(MachOp::X86UcomisdCc(_)) => {
            let src1 = get_op("X86UcomisdCc", operand_regs, 0)?;
            let src2 = get_op("X86UcomisdCc", operand_regs, 1)?;
            Ok(vec![MachInst::UcomisdRR {
                src1: Operand::Reg(src1),
                src2: Operand::Reg(src2),
            }])
        }
        Op::Mach(MachOp::X86UcomissCc(_)) => {
            let src1 = get_op("X86UcomissCc", operand_regs, 0)?;
            let src2 = get_op("X86UcomissCc", operand_regs, 1)?;
            Ok(vec![MachInst::UcomissRR {
                src1: Operand::Reg(src1),
                src2: Operand::Reg(src2),
            }])
        }
        Op::Mach(MachOp::X86Ucomisd) => {
            let src1 = get_op("X86Ucomisd", operand_regs, 0)?;
            let src2 = get_op("X86Ucomisd", operand_regs, 1)?;
            Ok(vec![MachInst::UcomisdRR {
                src1: Operand::Reg(src1),
                src2: Operand::Reg(src2),
            }])
        }
        Op::Mach(MachOp::X86Ucomiss) => {
            let src1 = get_op("X86Ucomiss", operand_regs, 0)?;
            let src2 = get_op("X86Ucomiss", operand_regs, 1)?;
            Ok(vec![MachInst::UcomissRR {
                src1: Operand::Reg(src1),
                src2: Operand::Reg(src2),
            }])
        }

        // Spill pseudo-ops are handled separately in lower_block_pure_ops,
        // not through lower_inst. They should never reach here.
        // StackAddr is lowered to an LEA from the frame pointer; handled by
        // the frame layout pass, not lower_inst.
        Op::Pseudo(PseudoOp::StackAddr(_)) => {
            unreachable!("StackAddr is lowered during frame layout, not lower_inst")
        }

        Op::Pseudo(PseudoOp::SpillStore(_))
        | Op::Pseudo(PseudoOp::SpillLoad(_))
        | Op::Pseudo(PseudoOp::XmmSpillStore(_))
        | Op::Pseudo(PseudoOp::XmmSpillLoad(_)) => {
            unreachable!("spill pseudo-ops are handled before lower_inst")
        }

        Op::Pseudo(PseudoOp::StoreBarrier)
        | Op::Pseudo(PseudoOp::VoidCallBarrier)
        | Op::Pseudo(PseudoOp::TerminatorArgs(_))
        | Op::Pseudo(PseudoOp::BranchCond) => {
            unreachable!("barrier pseudo-ops are skipped by lower_block_pure_ops")
        }
    }
}

/// The two facts `lower_block_pure_ops` needs about instructions it may not be
/// given: which VRegs a division defines, and which VRegs some `Proj0` reads.
///
/// The VRegs a division defines.
///
/// `X86Idiv`/`X86Div` leave the quotient in RAX and the remainder in RDX
/// whatever the allocator says, so a projection of one is a copy out of a
/// *fixed* register and the pair VReg names nothing. Lowering needs that to emit
/// the right source; the interference graph and the coalescing candidate list
/// need it to know that this projection's result cannot share its operand's
/// register.
pub(crate) fn division_dst_vregs(insts: &[ScheduledInst]) -> BTreeSet<VReg> {
    insts
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                Op::Mach(MachOp::X86Idiv(..)) | Op::Mach(MachOp::X86Div(..))
            )
        })
        .map(|i| i.dst)
        .collect()
}

/// Both must be computed over the WHOLE block. Lowering runs on each run of pure
/// ops between two barriers, so a projection and the op it projects routinely
/// land in different runs -- a division's remainder is often consumed before the
/// next call and its quotient after. Derived from the run alone, both questions
/// get a silently wrong answer:
///
/// - a `Proj0` whose division is in an earlier run reads the pair VReg's register
///   instead of RAX, and the quotient is never moved out of RAX at all;
/// - an ALU op whose `Proj0` is in a later run looks register-dead and gets
///   downgraded to a flags-only form, so its result is never materialized.
///
/// The second set is every VReg some instruction reads as a value: anything but
/// a `Proj1`, which takes only the flags. A `Proj0` is the usual reader, but not
/// the only one -- a split pair is stored right after its definition and its
/// `Proj0` reads the reload, and then the store is what needs the register.
pub(super) fn division_and_value_read_sets(
    insts: &[ScheduledInst],
) -> (BTreeSet<VReg>, BTreeSet<VReg>) {
    let div_dst_vregs = division_dst_vregs(insts);
    let value_read = insts
        .iter()
        .filter(|i| !matches!(i.op, Op::Pure(PureOp::Proj1)))
        .flat_map(|i| i.operands.iter().copied())
        .collect();
    (div_dst_vregs, value_read)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_block_pure_ops(
    insts: &[ScheduledInst],
    regalloc: &RegAllocResult,
    func: &Function,
    param_vreg_set: &BTreeSet<VReg>,
    frame_layout: &FrameLayout,
    slots: &SlotAllocator,
    vreg_types: &BTreeMap<VReg, Type>,
    arg_locs: &[ArgLoc],
    div_dst_vregs: &BTreeSet<VReg>,
    value_read: &BTreeSet<VReg>,
) -> Result<Vec<MachInst>, CompileError> {
    let mut result: Vec<MachInst> = Vec::new();
    let get_reg = |vreg: VReg| -> Option<Reg> {
        regalloc
            .assignment
            .get(&vreg)
            .copied()
            .and_then(crate::regalloc::Assignment::reg)
    };

    // Projections handled together with their division rather than on their own
    // turn. Taking the quotient and the remainder out of RAX and RDX is one
    // parallel copy: with `mov edx,eax` for the quotient emitted first, the
    // remainder is gone before the copy that reads it. `sequentialize_copies`
    // exists for exactly this and breaks the cycle through the scratch register.
    //
    // By position, not by result VReg: after coalescing one VReg can be the
    // result of several instructions, and `rem + 1` merged with the remainder
    // it adds to was skipped as if it were the projection.
    let mut handled_with_division: BTreeSet<usize> = BTreeSet::new();
    for (idx, inst) in insts.iter().enumerate() {
        if matches!(
            inst.op,
            Op::Mach(MachOp::X86Idiv(..)) | Op::Mach(MachOp::X86Div(..))
        ) {
            // The scheduler emits a division and its projections adjacently, so
            // that nothing can be allocated a register the division still owns.
            let projs: Vec<&ScheduledInst> = insts[idx + 1..]
                .iter()
                .take_while(|p| {
                    matches!(p.op, Op::Pure(PureOp::Proj0) | Op::Pure(PureOp::Proj1))
                        && p.operands.first() == Some(&inst.dst)
                })
                .collect();
            debug_assert!(
                !insts[idx + 1 + projs.len()..].iter().any(|p| {
                    matches!(p.op, Op::Pure(PureOp::Proj0) | Op::Pure(PureOp::Proj1))
                        && p.operands.first() == Some(&inst.dst)
                }),
                "a division's projections must follow it directly, or the register                  holding a result can be reallocated before the projection reads it"
            );
            handled_with_division.extend(idx + 1..idx + 1 + projs.len());
        }
    }

    for (idx, inst) in insts.iter().enumerate() {
        if handled_with_division.contains(&idx) {
            continue;
        }

        // Handle stack-passed function parameters (7th+ args in SysV ABI).
        if let Op::Pure(PureOp::Param(param_idx, ty)) = &inst.op {
            if !param_vreg_set.contains(&inst.dst)
                && let Some(dst_reg) = get_reg(inst.dst)
            {
                match arg_locs.get(*param_idx as usize) {
                    Some(ArgLoc::Stack { offset }) => {
                        let offset = *offset;
                        let addr = if frame_layout.uses_frame_pointer {
                            Addr {
                                base: Some(Reg::RBP),
                                index: None,
                                scale: 1,
                                disp: 16 + offset,
                            }
                        } else {
                            let n_callee = frame_layout.callee_saved.len() as i32;
                            let disp = n_callee * 8 + frame_layout.frame_size as i32 + 8 + offset;
                            Addr {
                                base: Some(Reg::RSP),
                                index: None,
                                scale: 1,
                                disp,
                            }
                        };
                        // A stack-passed argument is read with the instruction
                        // its register class addresses: the eight bytes of a
                        // double are not an `OpSize`, and asking for one is how
                        // this arm used to reject an F64 parameter outright.
                        result.push(match ty {
                            Type::F64 => MachInst::MovsdRM {
                                dst: Operand::Reg(dst_reg),
                                addr,
                            },
                            Type::F32 => MachInst::MovssRM {
                                dst: Operand::Reg(dst_reg),
                                addr,
                            },
                            _ => MachInst::MovRM {
                                size: OpSize::from_int_type(ty),
                                dst: Operand::Reg(dst_reg),
                                addr,
                            },
                        });
                    }
                    Some(ArgLoc::Reg(_)) => {
                        // Handled by the early param mov emission above.
                    }
                    None => {}
                }
            }
            continue;
        }

        // Skip function param ops (pre-colored to ABI arg regs). Only skip
        // when the op itself is Param — after coalescing, a later inst (e.g.
        // Proj0 or a phi-related copy) may legitimately write to the same
        // VReg and still needs lowering.
        if matches!(inst.op, Op::Pure(PureOp::Param(_, _))) {
            continue;
        }
        // Skip block param VRegs: their values arrive from predecessor phi copies.
        if matches!(inst.op, Op::Pure(PureOp::BlockParam(_, _, _))) {
            continue;
        }
        // Skip LoadResult VRegs: their values are produced by lower_effectful_op.
        if matches!(inst.op, Op::Pseudo(PseudoOp::LoadResult(_, _))) {
            continue;
        }
        // Skip CallResult VRegs: their values are captured after CallDirect in lower_effectful_op.
        if matches!(inst.op, Op::Pseudo(PseudoOp::CallResult(_, _))) {
            continue;
        }
        // Skip barrier pseudo-ops: they exist only for regalloc liveness.
        if matches!(
            inst.op,
            Op::Pseudo(PseudoOp::StoreBarrier)
                | Op::Pseudo(PseudoOp::VoidCallBarrier)
                | Op::Pseudo(PseudoOp::TerminatorArgs(_))
                | Op::Pseudo(PseudoOp::BranchCond)
        ) {
            continue;
        }

        // StackAddr: compute the address of a user stack slot as LEA dst, [spill_base + offset].
        // User stack slots are placed after regalloc spill slots in the frame.
        if let Op::Pseudo(PseudoOp::StackAddr(slot_idx)) = inst.op {
            if let Some(dst) = get_reg(inst.dst) {
                result.push(MachInst::Lea {
                    size: OpSize::S64,
                    dst: Operand::Reg(dst),
                    addr: user_slot_addr(func, regalloc, frame_layout, slot_idx),
                });
            }
            continue;
        }

        // Handle the spill sentinels, GPR and XMM alike. Both ends of every slot
        // are sized by `slot_store`/`slot_load` from what the slot holds.
        if is_spill_store(inst) || is_xmm_spill_store(inst) {
            let slot = spill_slot_of(inst);
            if let Some(src_reg) = inst.operands.first().and_then(|&v| get_reg(v)) {
                result.push(slot_store(frame_layout, slots, slot, src_reg));
            }
            continue;
        }
        if is_spill_load(inst) || is_xmm_spill_load(inst) {
            let slot = spill_slot_of(inst);
            if let Some(dst_reg) = get_reg(inst.dst) {
                result.push(slot_load(frame_layout, slots, slot, dst_reg));
            }
            continue;
        }

        let dst_reg_opt = get_reg(inst.dst);
        let op_regs: Vec<Option<Reg>> = inst.operands.iter().map(|&v| get_reg(v)).collect();

        // Look up the result type for this VReg and derive OpSize.
        // For Pair types (e.g., X86Add returns Pair(I64, Flags)), use the first element.
        // For Flags/FP types, default to S64 since they don't use GPR OpSize.
        //
        // A machine op with no type is a pass that minted a VReg and did not say
        // what it holds. Guessing 64 bits compares a zero-extended negative
        // number as a large positive one, so it is refused instead.
        if matches!(inst.op, Op::Mach(_)) && !vreg_types.contains_key(&inst.dst) {
            return Err(CompileError {
                phase: "lowering".into(),
                message: format!(
                    "{:?} defines v{}, whose type nothing recorded, so its width is unknown",
                    inst.op, inst.dst.0
                ),
                location: None,
            });
        }
        let result_size = vreg_types
            .get(&inst.dst)
            .map(|ty| match ty {
                Type::I8 | Type::I16 | Type::I32 | Type::I64 => OpSize::from_int_type(ty),
                Type::Pair(inner, _) => {
                    if inner.is_integer() {
                        OpSize::from_int_type(inner)
                    } else {
                        OpSize::S64
                    }
                }
                _ => OpSize::S64,
            })
            .unwrap_or(OpSize::S64);

        // X86CmpI: flag-only compare with a baked-in immediate. The OpSize
        // comes from the op itself (operand vreg may be a spill reload whose
        // type isn't in vreg_types).
        if let Op::Mach(MachOp::X86CmpI { imm, ty }) = &inst.op {
            let operand_reg = op_regs.first().copied().flatten();
            if let Some(reg) = operand_reg {
                let size = OpSize::from_int_type(ty);
                if *imm == 0 {
                    result.push(MachInst::TestRR {
                        size,
                        dst: Operand::Reg(reg),
                        src: Operand::Reg(reg),
                    });
                } else {
                    result.push(MachInst::CmpRI {
                        size,
                        dst: Operand::Reg(reg),
                        imm: *imm,
                    });
                }
                continue;
            }
        }

        // X86Sub with a dead difference: emit a flags-only `cmp` instead of
        // the destructive `mov dst, src_a; sub dst, src_b`. Saves two bytes
        // and a register clobber per compare-and-branch.
        //
        // The width is the OPERANDS' width. `result_size` reads the dst, and the
        // dst of a flags-only sub names a value nobody materialises -- when its
        // type was missing the 64-bit fallback compared a zero-extended negative
        // operand against a small positive one and inverted the branch.
        // `Op::Mach(MachOp::X86Sub)::result_type` requires both operands to share a type, so
        // either one answers, and asking them is not a second derivation of the
        // same fact but the only place it is stated about the comparison itself.
        if matches!(inst.op, Op::Mach(MachOp::X86Sub)) && !value_read.contains(&inst.dst) {
            let src_a = op_regs.first().copied().flatten();
            let src_b = op_regs.get(1).copied().flatten();
            if let (Some(a), Some(b)) = (src_a, src_b) {
                let size = inst
                    .operands
                    .iter()
                    .filter_map(|v| vreg_types.get(v))
                    .find(|t| t.is_integer())
                    .map_or(result_size, OpSize::from_int_type);
                result.push(MachInst::CmpRR {
                    size,
                    dst: Operand::Reg(a),
                    src: Operand::Reg(b),
                });
                continue;
            }
        }

        let machinsts = lower_op(
            &inst.op,
            inst.dst,
            dst_reg_opt,
            &inst.operands,
            &op_regs,
            result_size,
            div_dst_vregs,
        )
        .map_err(|msg| CompileError {
            phase: "lowering".into(),
            // The instruction's own VRegs name what has no register; the class
            // map and the allocator's trace answer the rest from them.
            message: format!(
                "{msg}: {:?} = {:?}({:?}) has registers {:?}",
                inst.dst, inst.op, inst.operands, op_regs
            ),
            location: Some(IrLocation {
                function: func.name.clone(),
                block: None,
                inst: None,
            }),
        })?;
        result.extend(machinsts);

        // Take both results out of RAX and RDX as one parallel copy, immediately
        // after the division. A projection whose destination is the register the
        // other result still occupies would otherwise destroy it.
        if let Op::Mach(MachOp::X86Idiv(ty)) | Op::Mach(MachOp::X86Div(ty)) = &inst.op {
            let size = OpSize::from_int_type(ty);
            let mut copies: Vec<(Reg, Reg)> = Vec::new();
            for p in insts[idx + 1..].iter().take_while(|p| {
                matches!(p.op, Op::Pure(PureOp::Proj0) | Op::Pure(PureOp::Proj1))
                    && p.operands.first() == Some(&inst.dst)
            }) {
                let src = if matches!(p.op, Op::Pure(PureOp::Proj0)) {
                    Reg::RAX
                } else {
                    Reg::RDX
                };
                // No register means the result is dead here.
                if let Some(dst) = get_reg(p.dst)
                    && dst != src
                {
                    copies.push((src, dst));
                }
            }
            if !copies.is_empty() {
                for step in crate::x86::abi::sequentialize_copies(&copies, Reg::R11) {
                    result.extend(crate::emit::phi_elim::copy_step_insts(step, size));
                }
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(dst: Operand, src: Operand) -> MachInst {
        MachInst::AddRR {
            size: OpSize::S32,
            dst,
            src,
        }
    }

    #[test]
    fn a_commutative_op_on_its_second_operand_register_is_one_instruction() {
        let insts = lower_binary_alu(
            "X86Add",
            true,
            OpSize::S32,
            Some(Reg::RCX),
            &[Some(Reg::RAX), Some(Reg::RCX)],
            add,
        )
        .unwrap();
        assert_eq!(
            insts,
            vec![add(Operand::Reg(Reg::RCX), Operand::Reg(Reg::RAX))]
        );
    }

    #[test]
    fn a_non_commutative_op_on_its_second_operand_register_saves_it_first() {
        let insts = lower_binary_alu(
            "X86Sub",
            false,
            OpSize::S32,
            Some(Reg::RCX),
            &[Some(Reg::RAX), Some(Reg::RCX)],
            add,
        )
        .unwrap();
        assert_eq!(insts.len(), 3);
        assert_eq!(
            insts[2],
            add(Operand::Reg(Reg::RCX), Operand::Reg(Reg::R11))
        );
    }
}
