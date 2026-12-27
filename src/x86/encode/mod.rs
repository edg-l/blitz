mod control;
mod gpr;
mod sse;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use crate::ir::condcode::CondCode;

use super::addr::Addr;
use super::inst::{AluOp, LabelId, MachInst, OpSize, Operand, float_opcode};
use super::reg::Reg;
use crate::ir::machine_code::MachineCode;
use crate::ir::vector::FloatOp;

// ── Relocation ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelocKind {
    /// 32-bit PC-relative
    PC32,
    /// 32-bit PC-relative through PLT
    PLT32,
    /// 64-bit absolute
    Abs64,
    /// 32-bit absolute (signed)
    Abs32S,
    /// 32-bit absolute, zero-extended
    Abs32,
    /// A thread-local variable's distance from the thread pointer, 32-bit signed
    TpOff32,
    /// 32-bit PC-relative, to where that distance is stored
    GotTpOff,
    /// 32-bit PC-relative, to where a symbol's address is stored
    RexGotPcRelX,
    /// 32-bit PC-relative, to what `__tls_get_addr` takes for a thread-local variable
    TlsGd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reloc {
    /// Byte offset in the output buffer where the relocation applies.
    pub offset: usize,
    pub kind: RelocKind,
    pub symbol: String,
    pub addend: i64,
}

// ── Label fixups ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
enum FixupKind {
    Rel8,
    Rel32,
}

#[derive(Debug, Clone)]
struct Fixup {
    /// Byte offset of the rel8/rel32 field in the buffer.
    offset: usize,
    target: LabelId,
    kind: FixupKind,
}

// ── Encoder ───────────────────────────────────────────────────────────────────

pub struct Encoder {
    pub buf: Vec<u8>,
    labels: BTreeMap<LabelId, usize>,
    fixups: Vec<Fixup>,
    pub relocations: Vec<Reloc>,
    /// Whether the function has 32-byte vectors. Every instruction on a vector register is
    /// then VEX-encoded.
    pub has_ymm: bool,
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            has_ymm: false,
            buf: Vec::new(),
            labels: BTreeMap::new(),
            fixups: Vec::new(),
            relocations: Vec::new(),
        }
    }

    // ── Low-level emit helpers ─────────────────────────────────────────────

    pub(super) fn emit_byte(&mut self, b: u8) {
        self.buf.push(b);
    }

    pub(super) fn emit_le16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn emit_le32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn emit_le64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    // ── REX prefix helpers ────────────────────────────────────────────────

    /// Emit a REX prefix byte: 0100WRXB.
    pub(super) fn emit_rex(&mut self, w: bool, reg: u8, index: u8, base: u8) {
        let mut rex = 0x40u8;
        if w {
            rex |= 0x08;
        }
        if reg > 7 {
            rex |= 0x04; // REX.R
        }
        if index > 7 {
            rex |= 0x02; // REX.X
        }
        if base > 7 {
            rex |= 0x01; // REX.B
        }
        self.emit_byte(rex);
    }

    /// Only emit REX if any bit would be set.
    pub(super) fn maybe_emit_rex(&mut self, w: bool, reg: u8, index: u8, base: u8) {
        if w || reg > 7 || index > 7 || base > 7 {
            self.emit_rex(w, reg, index, base);
        }
    }

    // ── OpSize prefix/REX helpers ─────────────────────────────────────────

    /// Emit the 0x66 operand-size override prefix for S16. Must be called BEFORE REX.
    pub(super) fn emit_size_prefix(&mut self, size: OpSize) {
        if size == OpSize::S16 {
            self.emit_byte(0x66);
        }
    }

    /// Emit the appropriate REX prefix for the given operand size.
    ///
    /// - S64: REX.W (sets W bit)
    /// - S8: bare REX (0x40) if any operand has hw_enc 4-7 (SPL/BPL/SIL/DIL),
    ///   plus R/X/B extension bits as needed
    /// - S32/S16: only emit REX if R/X/B extension bits are needed
    pub(super) fn emit_rex_for_size(&mut self, size: OpSize, reg: u8, index: u8, base: u8) {
        match size {
            OpSize::S64 => {
                self.emit_rex(true, reg, index, base);
            }
            OpSize::S8 => {
                if Self::needs_byte_rex(reg)
                    || Self::needs_byte_rex(index)
                    || Self::needs_byte_rex(base)
                    || reg > 7
                    || index > 7
                    || base > 7
                {
                    self.emit_rex(false, reg, index, base);
                }
            }
            OpSize::S32 | OpSize::S16 => {
                self.maybe_emit_rex(false, reg, index, base);
            }
        }
    }

    /// Returns true if the register hw_enc 4-7 requires a REX prefix in byte
    /// operations to access SPL/BPL/SIL/DIL (instead of AH/CH/DH/BH).
    pub(super) fn needs_byte_rex(reg: u8) -> bool {
        (4..=7).contains(&reg)
    }

    /// Emits the operand-size and REX prefixes of an instruction whose other operand is in
    /// memory. `reg` alone can name a byte register: the address registers are read whole.
    pub(super) fn emit_prefix_and_rex_mem(&mut self, size: OpSize, reg: u8, addr: &Addr) {
        self.emit_size_prefix(size);
        let (index, base) = Self::addr_regs(addr);
        if size == OpSize::S8 && Self::needs_byte_rex(reg) {
            self.emit_rex(false, reg, index, base);
        } else {
            self.maybe_emit_rex(size == OpSize::S64, reg, index, base);
        }
    }

    /// Emit operand-size prefix (0x66 for S16) followed by the appropriate
    /// REX prefix for `size`. This is the common preamble for nearly all
    /// general-purpose instruction encoders.
    pub(super) fn emit_prefix_and_rex(&mut self, size: OpSize, reg: u8, index: u8, base: u8) {
        self.emit_size_prefix(size);
        self.emit_rex_for_size(size, reg, index, base);
    }

    /// The hardware numbers of an address's index and base, 0 for one it does
    /// not have, as a REX prefix takes them.
    pub(super) fn addr_regs(addr: &Addr) -> (u8, u8) {
        let number = |r: Option<Reg>| r.map_or(0, |r| r.hw_enc());
        (number(addr.index), number(addr.base))
    }

    /// Emits an opcode that comes in a byte form, which is one less.
    pub(super) fn emit_sized_opcode(&mut self, size: OpSize, opcode: u8) {
        self.emit_byte(if size == OpSize::S8 {
            opcode & !1
        } else {
            opcode
        });
    }

    /// Emits an immediate of the operand's width. A 64-bit operand takes 32 bits,
    /// which the instruction sign-extends.
    pub(super) fn emit_imm(&mut self, size: OpSize, imm: i32) {
        match size {
            OpSize::S8 => self.emit_byte(imm as u8),
            OpSize::S16 => self.emit_le16(imm as u16),
            OpSize::S32 | OpSize::S64 => self.emit_le32(imm),
        }
    }

    /// Emits a 32-bit PC-relative field for the linker to fill. It counts from
    /// the end of the field, which is where the -4 comes from.
    pub(super) fn emit_symbol(&mut self, kind: RelocKind, symbol: &str) {
        self.relocations.push(Reloc {
            offset: self.buf.len(),
            kind,
            symbol: symbol.to_string(),
            addend: -4,
        });
        self.emit_le32(0);
    }

    /// Emits code that is encoded already.
    fn append_code(&mut self, asm: &MachineCode) {
        let start = self.buf.len();
        self.relocations
            .extend(asm.relocations.iter().map(|reloc| Reloc {
                offset: start + reloc.offset,
                ..reloc.clone()
            }));
        self.buf.extend_from_slice(&asm.code);
    }

    /// Emits a jump's displacement field, which `resolve_fixups` fills.
    fn emit_label(&mut self, kind: FixupKind, target: LabelId) {
        self.fixups.push(Fixup {
            offset: self.buf.len(),
            target,
            kind,
        });
        match kind {
            FixupKind::Rel8 => self.emit_byte(0),
            FixupKind::Rel32 => self.emit_le32(0),
        }
    }

    // ── ModRM / SIB ───────────────────────────────────────────────────────

    pub(super) fn emit_modrm(&mut self, mod_: u8, reg: u8, rm: u8) {
        self.emit_byte((mod_ << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    pub(super) fn emit_sib(&mut self, scale: u8, index: u8, base: u8) {
        let ss = match scale {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => unreachable!("invalid SIB scale {scale}"),
        };
        self.emit_byte((ss << 6) | ((index & 7) << 3) | (base & 7));
    }

    /// Encodes a memory operand after the opcode: ModRM, then a SIB byte and a
    /// displacement where the address needs them (Intel SDM vol. 2, 2.1.5).
    ///
    /// `reg_field` is the reg/opcode field in bits [5:3] of ModRM.
    pub(super) fn emit_addr(&mut self, reg_field: u8, addr: &Addr) {
        // In the r/m field, "a SIB byte follows". In a SIB index, "no index".
        const SIB: u8 = 4;
        // In a SIB base with mod 00, "no base, 32-bit displacement".
        const NO_BASE: u8 = 5;

        assert!(
            addr.index != Some(Reg::RSP),
            "RSP cannot be an index: its number means there is none"
        );
        let (scale, index) = addr.index.map_or((1, SIB), |r| (addr.scale, r.hw_enc()));
        let Some(base) = addr.base.map(|r| r.hw_enc()) else {
            self.emit_modrm(0b00, reg_field, SIB);
            self.emit_sib(scale, index, NO_BASE);
            self.emit_le32(addr.disp);
            return;
        };
        // RBP and R13 share a number with the forms that have no base, so with
        // them even a zero displacement is written out.
        let mod_ = if addr.disp == 0 && base & 7 != NO_BASE {
            0b00
        } else if Self::fits_i8(addr.disp) {
            0b01
        } else {
            0b10
        };
        // RSP and R12 share a number with the SIB escape.
        if addr.index.is_none() && base & 7 != SIB {
            self.emit_modrm(mod_, reg_field, base);
        } else {
            self.emit_modrm(mod_, reg_field, SIB);
            self.emit_sib(scale, index, base);
        }
        match mod_ {
            0b00 => {}
            0b01 => self.emit_byte(addr.disp as u8),
            _ => self.emit_le32(addr.disp),
        }
    }

    // ── Immediate-size helpers ─────────────────────────────────────────────

    pub(super) fn fits_i8(v: i32) -> bool {
        (-128..=127).contains(&v)
    }

    pub(super) fn fits_i32(v: i64) -> bool {
        v >= i32::MIN as i64 && v <= i32::MAX as i64
    }

    // ── Operand extraction ────────────────────────────────────────────────

    pub(super) fn expect_reg(op: &Operand) -> Reg {
        match op {
            Operand::Reg(r) => *r,
            _ => panic!("expected physical register, got {op:?}"),
        }
    }

    // ── Condition code -> TTN byte ────────────────────────────────────────

    pub(super) fn cc_byte(cc: CondCode) -> u8 {
        match cc {
            CondCode::Eq => 0x4,         // JE/JZ
            CondCode::Ne => 0x5,         // JNE/JNZ
            CondCode::Ult => 0x2,        // JB/JNAE/JC
            CondCode::Uge => 0x3,        // JAE/JNB/JNC
            CondCode::Ule => 0x6,        // JBE/JNA
            CondCode::Ugt => 0x7,        // JA/JNBE
            CondCode::Slt => 0xC,        // JL/JNGE
            CondCode::Sge => 0xD,        // JGE/JNL
            CondCode::Sle => 0xE,        // JLE/JNG
            CondCode::Sgt => 0xF,        // JG/JNLE
            CondCode::Parity => 0xA,     // JP/JPE
            CondCode::NotParity => 0xB,  // JNP/JPO
            CondCode::Overflow => 0x0,   // JO
            CondCode::NoOverflow => 0x1, // JNO
            CondCode::OrdEq | CondCode::UnordNe => {
                unreachable!("OrdEq/UnordNe must be expanded before encoding")
            }
        }
    }

    // ── Label management ──────────────────────────────────────────────────

    /// Bind a label to the current buffer position.
    pub fn bind_label(&mut self, label: LabelId) {
        self.labels.insert(label, self.buf.len());
    }

    /// How far into the code a bound label is.
    pub fn label_offset(&self, label: LabelId) -> usize {
        self.labels[&label]
    }

    /// Patch all recorded fixups using the bound label positions.
    pub fn resolve_fixups(&mut self) {
        for fixup in &self.fixups {
            let target = self.labels[&fixup.target];
            let offset = fixup.offset;
            match fixup.kind {
                FixupKind::Rel8 => {
                    let rel_i64 = target as i64 - (offset as i64 + 1);
                    // Checked in every build: past here the displacement is cut to
                    // a byte and the branch goes somewhere else.
                    assert!(
                        (-128..=127).contains(&rel_i64),
                        "Rel8 fixup out of range: target={} offset={} rel={} — branch relaxation should have widened to Rel32",
                        target,
                        offset,
                        rel_i64
                    );
                    self.buf[offset] = (rel_i64 as i8) as u8;
                }
                FixupKind::Rel32 => {
                    let rel = (target as i64 - (offset as i64 + 4)) as i32;
                    self.buf[offset..offset + 4].copy_from_slice(&rel.to_le_bytes());
                }
            }
        }
    }

    // ── Dispatch with short/near form selection ────────────────────────────

    /// Encode `inst`, using the short (rel8) jump form when `short` is true
    /// for `Jmp`/`Jcc`.  All other instructions ignore `short`.
    pub fn encode_inst_with_form(&mut self, inst: &MachInst, short: bool) {
        match inst {
            MachInst::Jmp { target } => {
                if short {
                    self.encode_jmp_short(*target);
                } else {
                    self.encode_jmp(*target);
                }
            }
            MachInst::Jcc { cc, target } => {
                if short {
                    self.encode_jcc_short(*cc, *target);
                } else {
                    self.encode_jcc(*cc, *target);
                }
            }
            _ => self.encode_inst(inst),
        }
    }

    // ── Top-level dispatch ────────────────────────────────────────────────

    #[expect(
        clippy::too_many_lines,
        reason = "an exhaustive table, one arm per instruction"
    )]
    pub fn encode_inst(&mut self, inst: &MachInst) {
        let reg = Self::expect_reg;
        match inst {
            MachInst::MovRR { size, dst, src } => self.encode_mov_rr(*size, reg(dst), reg(src)),
            MachInst::MovRI { size, dst, imm } => self.encode_mov_ri(*size, reg(dst), *imm),
            MachInst::MovRM { size, dst, addr } => self.encode_mov_rm(*size, reg(dst), addr),
            MachInst::MovMR { size, addr, src } => self.encode_mov_mr(*size, addr, reg(src)),
            MachInst::MovMI { size, addr, imm } => self.encode_mov_mi(*size, addr, *imm),
            MachInst::AddRR { size, dst, src } => self.encode_add_rr(*size, reg(dst), reg(src)),
            MachInst::AddRI { size, dst, imm } => self.encode_add_ri(*size, reg(dst), *imm),
            MachInst::Volatile(inst) => self.encode_inst(inst),
            MachInst::Asm(asm) => self.append_code(asm),
            MachInst::Xchg { size, addr, reg: r } => self.encode_xchg_mr(*size, addr, reg(r)),
            MachInst::LockXadd { size, addr, reg: r } => {
                self.encode_locked_mr(*size, 0xC1, addr, reg(r));
            }
            MachInst::LockCmpxchg { size, addr, src } => {
                self.encode_locked_mr(*size, 0xB1, addr, reg(src));
            }
            MachInst::LockAluMR {
                op,
                size,
                addr,
                src,
            } => self.encode_locked_alu_mr(*op, *size, addr, reg(src)),
            MachInst::LockFetchLoop {
                op,
                size,
                addr,
                src,
            } => self.encode_fetch_loop(*op, *size, addr, reg(src)),
            MachInst::Mfence => self.encode_mfence(),
            MachInst::Cld => self.buf.push(0xFC),
            MachInst::Iretq => self.buf.extend([0x48, 0xCF]),
            MachInst::AluMR {
                op,
                size,
                addr,
                src,
            } => self.encode_alu_mr(*op, *size, addr, reg(src)),
            MachInst::AluMI {
                op,
                size,
                addr,
                imm,
            } => self.encode_alu_mi(*op, *size, addr, *imm),
            MachInst::SubRR { size, dst, src } => self.encode_sub_rr(*size, reg(dst), reg(src)),
            MachInst::SubRI { size, dst, imm } => self.encode_sub_ri(*size, reg(dst), *imm),
            MachInst::AndRR { size, dst, src } => self.encode_and_rr(*size, reg(dst), reg(src)),
            MachInst::AndRI { size, dst, imm } => self.encode_and_ri(*size, reg(dst), *imm),
            MachInst::OrRR { size, dst, src } => self.encode_or_rr(*size, reg(dst), reg(src)),
            MachInst::OrRI { size, dst, imm } => self.encode_or_ri(*size, reg(dst), *imm),
            MachInst::XorRR { size, dst, src } => self.encode_xor_rr(*size, reg(dst), reg(src)),
            MachInst::XorRI { size, dst, imm } => self.encode_xor_ri(*size, reg(dst), *imm),
            MachInst::ShlRI { size, dst, imm } => self.encode_shl_ri(*size, reg(dst), *imm),
            MachInst::ShrRI { size, dst, imm } => self.encode_shr_ri(*size, reg(dst), *imm),
            MachInst::SarRI { size, dst, imm } => self.encode_sar_ri(*size, reg(dst), *imm),
            MachInst::RolRI { size, dst, imm } => self.encode_rol_ri(*size, reg(dst), *imm),
            MachInst::ShldRRI {
                size,
                dst,
                src,
                imm,
            } => self.encode_shld_rri(*size, reg(dst), reg(src), *imm),
            MachInst::BtsRR { size, dst, src } => self.encode_bts_rr(*size, reg(dst), reg(src)),
            MachInst::BtrRR { size, dst, src } => self.encode_btr_rr(*size, reg(dst), reg(src)),
            MachInst::BtcRR { size, dst, src } => self.encode_btc_rr(*size, reg(dst), reg(src)),
            MachInst::BtsRI { size, dst, imm } => self.encode_bts_ri(*size, reg(dst), *imm),
            MachInst::BtrRI { size, dst, imm } => self.encode_btr_ri(*size, reg(dst), *imm),
            MachInst::BtcRI { size, dst, imm } => self.encode_btc_ri(*size, reg(dst), *imm),
            MachInst::ShlRCL { size, dst } => self.encode_shl_rcl(*size, reg(dst)),
            MachInst::RolRCL { size, dst } => self.encode_rol_rcl(*size, reg(dst)),
            MachInst::Bswap { size, dst } => self.encode_bswap(*size, reg(dst)),
            MachInst::AdcRR { size, dst, src } => self.encode_adc_rr(*size, reg(dst), reg(src)),
            MachInst::AdcRI { size, dst, imm } => self.encode_adc_ri(*size, reg(dst), *imm),
            MachInst::SbbRR { size, dst, src } => self.encode_sbb_rr(*size, reg(dst), reg(src)),
            MachInst::SbbRI { size, dst, imm } => self.encode_sbb_ri(*size, reg(dst), *imm),
            MachInst::ShrRCL { size, dst } => self.encode_shr_rcl(*size, reg(dst)),
            MachInst::SarRCL { size, dst } => self.encode_sar_rcl(*size, reg(dst)),
            MachInst::Imul2RR { size, dst, src } => self.encode_imul2_rr(*size, reg(dst), reg(src)),
            MachInst::BitScan {
                end,
                size,
                dst,
                src,
            } => self.encode_bit_scan(*end, *size, reg(dst), reg(src)),
            MachInst::Bits {
                op,
                size,
                dst,
                src,
                second,
            } => self.encode_bits(*op, *size, reg(dst), reg(src), second.as_ref().map(reg)),
            MachInst::Rorx {
                size,
                dst,
                src,
                imm,
            } => self.encode_rorx(*size, reg(dst), reg(src), *imm),
            MachInst::Imul3RRI {
                size,
                dst,
                src,
                imm,
            } => self.encode_imul3_rri(*size, reg(dst), reg(src), *imm),
            MachInst::Lea { size, dst, addr } => self.encode_lea(*size, reg(dst), addr),
            MachInst::CmpRR { size, dst, src } => self.encode_cmp_rr(*size, reg(dst), reg(src)),
            MachInst::CmpRI { size, dst, imm } => self.encode_cmp_ri(*size, reg(dst), *imm),
            MachInst::TestRR { size, dst, src } => self.encode_test_rr(*size, reg(dst), reg(src)),
            MachInst::TestRI { size, dst, imm } => self.encode_test_ri(*size, reg(dst), *imm),
            MachInst::Push { src } => self.encode_push(reg(src)),
            MachInst::PushM { addr } => self.encode_push_m(addr),
            MachInst::Pop { dst } => self.encode_pop(reg(dst)),
            MachInst::CallDirect {
                target,
                thread_local: true,
                ..
            } => self.encode_call_thread_local(target),
            MachInst::CallDirect { target, .. } => self.encode_call_direct(target),
            MachInst::CallIndirect { target, .. } => self.encode_call_indirect(reg(target)),
            MachInst::Ret => self.encode_ret(),
            MachInst::Jmp { target } => self.encode_jmp(*target),
            // The epilogue is emitted by the caller of `encode_inst`, which is the
            // only place that has the frame layout -- see `compile::mod`'s encode
            // loop, which treats this the same way it treats `Ret`.
            MachInst::TailCallDirect { target, .. } => self.encode_jmp_direct(target),
            MachInst::TailCallIndirect { target, .. } => self.encode_jmp_indirect(reg(target)),
            MachInst::Jcc { cc, target } => self.encode_jcc(*cc, *target),
            MachInst::TableJmp { base, index, .. } => {
                self.encode_jmp_mem(&Addr::new(Some(reg(base)), Some(reg(index)), 8, 0));
            }
            MachInst::Setcc { cc, dst } => self.encode_setcc(*cc, reg(dst)),
            MachInst::SbbSelf { size, dst } => self.encode_sbb_rr(*size, reg(dst), reg(dst)),
            MachInst::Cmov { size, cc, dst, src } => {
                self.encode_cmov(*size, *cc, reg(dst), reg(src))
            }
            MachInst::Cdq => self.encode_cdq(),
            MachInst::Cqo => self.encode_cqo(),
            MachInst::Cwd => self.encode_cwd(),
            MachInst::Idiv { size, src } => self.encode_idiv(*size, reg(src)),
            MachInst::Div { size, src } => self.encode_div(*size, reg(src)),
            MachInst::MulWide { signed, src } => self.encode_mul_wide(*signed, reg(src)),
            MachInst::Neg { size, dst } => self.encode_neg(*size, reg(dst)),
            MachInst::Not { size, dst } => self.encode_not(*size, reg(dst)),
            MachInst::Inc { size, dst } => self.encode_inc(*size, reg(dst)),
            MachInst::Dec { size, dst } => self.encode_dec(*size, reg(dst)),
            MachInst::Nop { size } => self.encode_nop(*size),
            MachInst::MovzxBR { dst, src } => self.encode_movzx_br(reg(dst), reg(src)),
            MachInst::MovsxBR { dst, src } => self.encode_movsx_br(reg(dst), reg(src)),
            MachInst::MovzxWR { dst, src } => self.encode_movzx_wr(reg(dst), reg(src)),
            MachInst::MovsxWR { dst, src } => self.encode_movsx_wr(reg(dst), reg(src)),
            MachInst::MovzxBRM { dst, addr } => self.encode_movzx_brm(reg(dst), addr),
            MachInst::MovzxWRM { dst, addr } => self.encode_movzx_wrm(reg(dst), addr),
            MachInst::MovsxBRM { dst, addr } => self.encode_movsx_brm(reg(dst), addr),
            MachInst::MovsxWRM { dst, addr } => self.encode_movsx_wrm(reg(dst), addr),
            MachInst::MovsxDR { dst, src } => self.encode_movsx_dr(reg(dst), reg(src)),
            MachInst::MovdquRR { dst, src } => self.encode_movdqu_rr(reg(dst), reg(src)),
            MachInst::MovdquRM { dst, addr } => self.encode_movdqu_rm(reg(dst), addr),
            MachInst::MovdquMR { addr, src } => self.encode_movdqu_mr(addr, reg(src)),
            MachInst::MovapsRR { dst, src } => self.encode_movaps_rr(reg(dst), reg(src)),
            MachInst::PxorRR { dst, src } => self.encode_pxor_rr(reg(dst), reg(src)),
            MachInst::SseRR { op, dst, src } => self.encode_sse_binary(*op, reg(dst), reg(src)),
            MachInst::SseShiftI {
                op,
                lanes,
                dst,
                imm,
            } => self.encode_sse_shift_imm(*op, *lanes, reg(dst), *imm),
            MachInst::IntsToFloats { dst, src, to } => {
                self.encode_ints_to_floats(reg(dst), reg(src), *to);
            }
            MachInst::YmmRR { op, dst, a, b } => {
                self.encode_ymm_binary(*op, reg(dst), reg(a), reg(b));
            }
            MachInst::YmmShiftI {
                op,
                lanes,
                dst,
                src,
                imm,
            } => self.encode_ymm_shift_imm(*op, *lanes, reg(dst), reg(src), *imm),
            MachInst::YmmPshufd { dst, src, imm } => {
                self.encode_ymm_pshufd(reg(dst), reg(src), *imm);
            }
            MachInst::YmmIntsToFloats { dst, src } => {
                self.encode_ymm_ints_to_floats(reg(dst), reg(src));
            }
            MachInst::YmmLoad { dst, addr } => self.encode_ymm_load(reg(dst), addr),
            MachInst::YmmStore { addr, src } => self.encode_ymm_store(addr, reg(src)),
            MachInst::YmmLow { dst, src } => self.encode_ymm_low(reg(dst), reg(src)),
            MachInst::YmmBroadcast { lanes, dst, src } => {
                self.encode_ymm_broadcast(*lanes, reg(dst), reg(src));
            }
            MachInst::YmmHigh { dst, src } => self.encode_ymm_high(reg(dst), reg(src)),
            MachInst::YmmJoin { dst, low, high } => {
                self.encode_ymm_join(reg(dst), reg(low), reg(high));
            }
            MachInst::YmmTwiceConst { dst, bits } => {
                self.encode_ymm_twice_rip(reg(dst), &crate::x86::inst::vconst_symbol(*bits));
            }
            MachInst::ZeroUpper => self.encode_zero_upper(),
            MachInst::Pshufd { dst, src, imm } => self.encode_pshufd(reg(dst), reg(src), *imm),
            MachInst::MovdToXmm { dst, src } => self.encode_movd_to_xmm(reg(dst), reg(src)),
            MachInst::MovdFromXmm { dst, src } => self.encode_movd_from_xmm(reg(dst), reg(src)),
            MachInst::MovdquConst { dst, bits } => {
                self.encode_movdqu_rip(reg(dst), &crate::x86::inst::vconst_symbol(*bits))
            }
            MachInst::MovsdRM { dst, addr } => self.encode_movsd_rm(reg(dst), addr),
            MachInst::FloatRM {
                op,
                double,
                dst,
                addr,
            } => self.encode_float_rm(*op, *double, reg(dst), addr),
            MachInst::MovsdMR { addr, src } => self.encode_movsd_mr(addr, reg(src)),
            MachInst::MovssRM { dst, addr } => self.encode_movss_rm(reg(dst), addr),
            MachInst::MovssMR { addr, src } => self.encode_movss_mr(addr, reg(src)),
            MachInst::AddsdRR { dst, src } => self.encode_addsd_rr(reg(dst), reg(src)),
            MachInst::SubsdRR { dst, src } => self.encode_subsd_rr(reg(dst), reg(src)),
            MachInst::MulsdRR { dst, src } => self.encode_mulsd_rr(reg(dst), reg(src)),
            MachInst::DivsdRR { dst, src } => self.encode_divsd_rr(reg(dst), reg(src)),
            MachInst::SqrtsdRR { dst, src } => self.encode_sqrtsd_rr(reg(dst), reg(src)),
            MachInst::AddssRR { dst, src } => self.encode_addss_rr(reg(dst), reg(src)),
            MachInst::SubssRR { dst, src } => self.encode_subss_rr(reg(dst), reg(src)),
            MachInst::MulssRR { dst, src } => self.encode_mulss_rr(reg(dst), reg(src)),
            MachInst::DivssRR { dst, src } => self.encode_divss_rr(reg(dst), reg(src)),
            MachInst::SqrtssRR { dst, src } => self.encode_sqrtss_rr(reg(dst), reg(src)),
            MachInst::UcomisdRR { src1, src2 } => self.encode_ucomisd_rr(reg(src1), reg(src2)),
            MachInst::UcomissRR { src1, src2 } => self.encode_ucomiss_rr(reg(src1), reg(src2)),
            MachInst::Cvtsi2sdRR { size, dst, src } => {
                self.encode_cvtsi2sd_rr(*size, reg(dst), reg(src))
            }
            MachInst::Cvtsi2ssRR { size, dst, src } => {
                self.encode_cvtsi2ss_rr(*size, reg(dst), reg(src))
            }
            MachInst::Cvttsd2siRR { dst, src } => self.encode_cvttsd2si_rr(reg(dst), reg(src)),
            MachInst::Cvttss2siRR { dst, src } => self.encode_cvttss2si_rr(reg(dst), reg(src)),
            MachInst::Cvtsd2ssRR { dst, src } => self.encode_cvtsd2ss_rr(reg(dst), reg(src)),
            MachInst::Cvtss2sdRR { dst, src } => self.encode_cvtss2sd_rr(reg(dst), reg(src)),
            MachInst::MovqToXmm { dst, src } => self.encode_movq_to_xmm(reg(dst), reg(src)),
            MachInst::MovqFromXmm { dst, src } => self.encode_movq_from_xmm(reg(dst), reg(src)),
            MachInst::LeaRipRelative { dst, symbol } => {
                self.encode_lea_rip_relative(reg(dst), symbol)
            }
            MachInst::LoadGotEntry { dst, symbol } => self.encode_load_got_entry(reg(dst), symbol),
            MachInst::LoadThreadPointer { dst } => self.encode_load_thread_pointer(reg(dst)),
            MachInst::LeaThreadLocal { dst, symbol } => {
                self.encode_lea_thread_local(reg(dst), symbol)
            }
            MachInst::LoadThreadOffset { dst, symbol } => {
                self.encode_load_thread_offset(reg(dst), symbol)
            }
        }
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

// ── inst_size ─────────────────────────────────────────────────────────────────

/// Return the encoded byte size of `inst` using a scratch encoder.
///
/// For `Jmp`/`Jcc` this returns the **near** (rel32) size; callers that need
/// the short size should use the constants in `emit::relax` directly.
///
/// `has_ymm` is whether the function has 32-byte vectors ([`Encoder::has_ymm`]), which changes how
/// its 16-byte ones are encoded.
pub fn inst_size(inst: &MachInst, has_ymm: bool) -> usize {
    let mut scratch = Encoder::new();
    scratch.has_ymm = has_ymm;
    scratch.encode_inst(inst);
    scratch.buf.len()
}
