use super::*;
use crate::ir::op::{BitEnd, BitInst};
use crate::x86::abi::SCRATCH_GPR;

impl Encoder {
    // ── Instruction encoders ──────────────────────────────────────────────

    /// MOV r/m, r  — used as the canonical RR form.
    pub fn encode_mov_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, s, 0, d);
        self.emit_sized_opcode(size, 0x89);
        self.emit_modrm(0b11, s, d);
    }

    /// MOV r, imm.
    pub fn encode_mov_ri(&mut self, size: OpSize, dst: Reg, imm: i64) {
        let d = dst.hw_enc();
        match size {
            // The 32-bit form clears the upper half.
            OpSize::S64 if u32::try_from(imm).is_ok() => self.encode_mov_ri(OpSize::S32, dst, imm),
            OpSize::S64 => {
                if Self::fits_i32(imm) {
                    self.emit_rex(true, 0, 0, d);
                    self.emit_byte(0xC7);
                    self.emit_modrm(0b11, 0, d);
                    self.emit_le32(imm as i32);
                } else {
                    self.emit_rex(true, 0, 0, d);
                    self.emit_byte(0xB8 | (d & 7));
                    self.emit_le64(imm);
                }
            }
            OpSize::S32 => {
                // B8+rd + imm32 (no REX.W; upper 32 bits auto-zeroed)
                self.maybe_emit_rex(false, 0, 0, d);
                self.emit_byte(0xB8 | (d & 7));
                self.emit_le32(imm as i32);
            }
            OpSize::S16 => {
                self.emit_size_prefix(size);
                self.maybe_emit_rex(false, 0, 0, d);
                self.emit_byte(0xB8 | (d & 7));
                self.emit_le16(imm as u16);
            }
            OpSize::S8 => {
                self.emit_rex_for_size(size, 0, 0, d);
                self.emit_byte(0xB0 | (d & 7));
                self.emit_byte(imm as u8);
            }
        }
    }

    /// MOV r, r/m  (load from memory).
    pub fn encode_mov_rm(&mut self, size: OpSize, dst: Reg, addr: &Addr) {
        let d = dst.hw_enc();
        self.emit_prefix_and_rex_mem(size, d, addr);
        self.emit_sized_opcode(size, 0x8B);
        self.emit_addr(d, addr);
    }

    /// MOV r/m, r  (store to memory).
    pub fn encode_mov_mr(&mut self, size: OpSize, addr: &Addr, src: Reg) {
        let s = src.hw_enc();
        self.emit_prefix_and_rex_mem(size, s, addr);
        self.emit_sized_opcode(size, 0x89);
        self.emit_addr(s, addr);
    }

    /// MOV r/m, imm  (store an immediate to memory).
    ///
    /// The immediate is sign-extended to the operand size, so a 64-bit store
    /// takes only what fits in `imm32`; the caller checks that.
    pub fn encode_mov_mi(&mut self, size: OpSize, addr: &Addr, imm: i32) {
        self.emit_prefix_and_rex_mem(size, 0, addr);
        self.emit_sized_opcode(size, 0xC7);
        self.emit_addr(0, addr);
        self.emit_imm(size, imm);
    }

    // ── ALU helpers ───────────────────────────────────────────────────────

    /// Encode a reg-reg ALU op.
    /// `opcode` is the r/m, r form (e.g. 0x01 for ADD).
    fn encode_alu_rr(&mut self, size: OpSize, opcode: u8, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, s, 0, d);
        self.emit_sized_opcode(size, opcode);
        self.emit_modrm(0b11, s, d);
    }

    /// `op r/m, imm`, for ADD, SUB, AND, OR, XOR and CMP. `slash_n` is the
    /// ModRM extension that names the operation, and `rax_op` the opcode of the
    /// form that has RAX built in.
    fn encode_alu_ri(&mut self, size: OpSize, slash_n: u8, rax_op: u8, dst: Reg, imm: i32) {
        let d = dst.hw_enc();
        self.emit_prefix_and_rex(size, 0, 0, d);
        if size != OpSize::S8 && Self::fits_i8(imm) {
            // Sign-extended to the operand's width.
            self.emit_byte(0x83);
            self.emit_modrm(0b11, slash_n, d);
            self.emit_byte(imm as u8);
            return;
        }
        if size != OpSize::S8 && dst == Reg::RAX {
            self.emit_byte(rax_op);
        } else {
            self.emit_sized_opcode(size, 0x81);
            self.emit_modrm(0b11, slash_n, d);
        }
        self.emit_imm(size, imm);
    }

    /// `op r/m, r`.
    pub fn encode_alu_mr(&mut self, op: AluOp, size: OpSize, addr: &Addr, src: Reg) {
        let opcode = op.mr_opcode();
        let s = src.hw_enc();
        self.emit_prefix_and_rex_mem(size, s, addr);
        self.emit_sized_opcode(size, opcode);
        self.emit_addr(s, addr);
    }

    /// XCHG r/m, r.
    pub fn encode_xchg_mr(&mut self, size: OpSize, addr: &Addr, reg: Reg) {
        let r = reg.hw_enc();
        self.emit_prefix_and_rex_mem(size, r, addr);
        self.emit_sized_opcode(size, 0x87);
        self.emit_addr(r, addr);
    }

    /// `LOCK op r/m, r` for the two-byte opcodes `0F opcode`: XADD and CMPXCHG.
    pub fn encode_locked_mr(&mut self, size: OpSize, opcode: u8, addr: &Addr, reg: Reg) {
        let r = reg.hw_enc();
        // Legacy prefixes come in any order, but all of them before REX, which the
        // next call emits (Intel SDM volume 2, 2.1.1 and 2.2.1).
        self.emit_byte(0xF0);
        self.emit_prefix_and_rex_mem(size, r, addr);
        self.emit_byte(0x0F);
        self.emit_sized_opcode(size, opcode);
        self.emit_addr(r, addr);
    }

    /// `LOCK op r/m, r`.
    pub fn encode_locked_alu_mr(&mut self, op: AluOp, size: OpSize, addr: &Addr, src: Reg) {
        self.emit_byte(0xF0);
        self.encode_alu_mr(op, size, addr, src);
    }

    /// The loop [`MachInst::LockFetchLoop`](crate::x86::inst::MachInst::LockFetchLoop) spells
    /// out. The bits above `size` are of no account in the scratch register.
    pub fn encode_fetch_loop(&mut self, op: AluOp, size: OpSize, addr: &Addr, src: Reg) {
        let again = self.buf.len();
        self.encode_mov_rr(OpSize::S64, SCRATCH_GPR, Reg::RAX);
        self.encode_alu_rr(OpSize::S64, op.mr_opcode(), SCRATCH_GPR, src);
        self.encode_locked_mr(size, 0xB1, addr, SCRATCH_GPR);
        let back = again as i64 - (self.buf.len() as i64 + 2);
        self.emit_byte(0x75);
        self.emit_byte(i8::try_from(back).expect("four instructions are in reach") as u8);
    }

    pub fn encode_mfence(&mut self) {
        for byte in [0x0F, 0xAE, 0xF0] {
            self.emit_byte(byte);
        }
    }

    /// `op r/m, imm`, sign-extended from eight bits where that holds the value.
    pub fn encode_alu_mi(&mut self, op: AluOp, size: OpSize, addr: &Addr, imm: i32) {
        self.emit_prefix_and_rex_mem(size, 0, addr);
        let short = Self::fits_i8(imm);
        self.emit_byte(match size {
            OpSize::S8 => 0x80,
            _ if short => 0x83,
            _ => 0x81,
        });
        self.emit_addr(op.imm_extension(), addr);
        if short {
            self.emit_byte(imm as u8);
        } else {
            self.emit_imm(size, imm);
        }
    }

    pub fn encode_add_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x01, dst, src);
    }

    pub fn encode_add_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 0, 0x05, dst, imm);
    }

    pub fn encode_sub_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x29, dst, src);
    }

    pub fn encode_sbb_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x19, dst, src);
    }

    pub fn encode_sbb_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 3, 0x1D, dst, imm);
    }

    pub fn encode_adc_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x11, dst, src);
    }

    pub fn encode_adc_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 2, 0x15, dst, imm);
    }

    pub fn encode_sub_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 5, 0x2D, dst, imm);
    }

    pub fn encode_and_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x21, dst, src);
    }

    pub fn encode_and_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 4, 0x25, dst, imm);
    }

    pub fn encode_or_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x09, dst, src);
    }

    pub fn encode_or_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 1, 0x0D, dst, imm);
    }

    pub fn encode_xor_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x31, dst, src);
    }

    pub fn encode_xor_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 6, 0x35, dst, imm);
    }

    pub fn encode_cmp_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_alu_rr(size, 0x39, dst, src);
    }

    pub fn encode_cmp_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        self.encode_alu_ri(size, 7, 0x3D, dst, imm);
    }

    pub fn encode_test_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, s, 0, d);
        self.emit_sized_opcode(size, 0x85);
        self.emit_modrm(0b11, s, d);
    }

    pub fn encode_test_ri(&mut self, size: OpSize, dst: Reg, imm: i32) {
        let d = dst.hw_enc();
        self.emit_prefix_and_rex(size, 0, 0, d);
        if size != OpSize::S8 && dst == Reg::RAX {
            self.emit_byte(0xA9);
        } else {
            self.emit_sized_opcode(size, 0xF7);
            self.emit_modrm(0b11, 0, d);
        }
        self.emit_imm(size, imm);
    }

    // ── Shifts ────────────────────────────────────────────────────────────

    fn encode_shift_ri(&mut self, size: OpSize, slash_n: u8, dst: Reg, imm: u8) {
        let d = dst.hw_enc();
        self.emit_prefix_and_rex(size, 0, 0, d);
        if imm == 1 {
            self.emit_sized_opcode(size, 0xD1);
            self.emit_modrm(0b11, slash_n, d);
        } else {
            self.emit_sized_opcode(size, 0xC1);
            self.emit_modrm(0b11, slash_n, d);
            self.emit_byte(imm);
        }
    }

    fn encode_shift_cl(&mut self, size: OpSize, slash_n: u8, dst: Reg) {
        let d = dst.hw_enc();
        self.emit_prefix_and_rex(size, 0, 0, d);
        self.emit_sized_opcode(size, 0xD3);
        self.emit_modrm(0b11, slash_n, d);
    }

    pub fn encode_shl_ri(&mut self, size: OpSize, dst: Reg, imm: u8) {
        self.encode_shift_ri(size, 4, dst, imm);
    }

    pub fn encode_shr_ri(&mut self, size: OpSize, dst: Reg, imm: u8) {
        self.encode_shift_ri(size, 5, dst, imm);
    }

    pub fn encode_rol_ri(&mut self, size: OpSize, dst: Reg, imm: u8) {
        self.encode_shift_ri(size, 0, dst, imm);
    }

    pub fn encode_sar_ri(&mut self, size: OpSize, dst: Reg, imm: u8) {
        self.encode_shift_ri(size, 7, dst, imm);
    }

    /// `SHLD r/m, r, imm8` -- 0F A4 /r ib. The shifted-in operand is the ModRM
    /// reg field and the destination is r/m, the opposite of the ALU forms.
    pub fn encode_shld_rri(&mut self, size: OpSize, dst: Reg, src: Reg, imm: u8) {
        assert!(size != OpSize::S8, "SHLD has no byte form");
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, s, 0, d);
        self.emit_byte(0x0F);
        self.emit_byte(0xA4);
        self.emit_modrm(0b11, s, d);
        self.emit_byte(imm);
    }

    /// `BTS`/`BTR`/`BTC r/m, r` -- 0F AB /r, 0F B3 /r, 0F BB /r. The bit index
    /// is the ModRM reg field and the value operated on is r/m, as in `SHLD`.
    fn encode_bit_rr(&mut self, size: OpSize, opcode: u8, dst: Reg, src: Reg) {
        assert!(
            size != OpSize::S8,
            "BT-group instructions have no byte form"
        );
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, s, 0, d);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, s, d);
    }

    pub fn encode_bts_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_bit_rr(size, 0xAB, dst, src);
    }

    pub fn encode_btr_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_bit_rr(size, 0xB3, dst, src);
    }

    pub fn encode_btc_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        self.encode_bit_rr(size, 0xBB, dst, src);
    }

    /// `BTS`/`BTR`/`BTC r/m, imm8` -- 0F BA /5 ib, /6 ib, /7 ib. One opcode for
    /// the group, the operation in the ModRM reg field.
    fn encode_bit_ri(&mut self, size: OpSize, slash_n: u8, dst: Reg, imm: u8) {
        assert!(
            size != OpSize::S8,
            "BT-group instructions have no byte form"
        );
        let d = dst.hw_enc();
        self.emit_prefix_and_rex(size, 0, 0, d);
        self.emit_byte(0x0F);
        self.emit_byte(0xBA);
        self.emit_modrm(0b11, slash_n, d);
        self.emit_byte(imm);
    }

    pub fn encode_bts_ri(&mut self, size: OpSize, dst: Reg, imm: u8) {
        self.encode_bit_ri(size, 5, dst, imm);
    }

    pub fn encode_btr_ri(&mut self, size: OpSize, dst: Reg, imm: u8) {
        self.encode_bit_ri(size, 6, dst, imm);
    }

    pub fn encode_btc_ri(&mut self, size: OpSize, dst: Reg, imm: u8) {
        self.encode_bit_ri(size, 7, dst, imm);
    }

    pub fn encode_shl_rcl(&mut self, size: OpSize, dst: Reg) {
        self.encode_shift_cl(size, 4, dst);
    }

    pub fn encode_rol_rcl(&mut self, size: OpSize, dst: Reg) {
        self.encode_shift_cl(size, 0, dst);
    }

    /// `BSWAP r` -- 0F C8+r, of 32 or 64 bits.
    pub fn encode_bswap(&mut self, size: OpSize, dst: Reg) {
        assert!(
            matches!(size, OpSize::S32 | OpSize::S64),
            "a byte swap of {size:?}"
        );
        let d = dst.hw_enc();
        self.emit_rex_for_size(size, 0, 0, d);
        self.emit_byte(0x0F);
        self.emit_byte(0xC8 | (d & 7));
    }

    pub fn encode_shr_rcl(&mut self, size: OpSize, dst: Reg) {
        self.encode_shift_cl(size, 5, dst);
    }

    pub fn encode_sar_rcl(&mut self, size: OpSize, dst: Reg) {
        self.encode_shift_cl(size, 7, dst);
    }

    // ── IMUL ──────────────────────────────────────────────────────────────

    pub fn encode_imul2_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        assert!(size != OpSize::S8, "IMUL has no byte form");
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(0xAF);
        self.emit_modrm(0b11, d, s);
    }

    /// `tzcnt dst, src`, which is `bsf` with a prefix, or `bsr dst, src`.
    pub fn encode_bit_scan(&mut self, end: BitEnd, size: OpSize, dst: Reg, src: Reg) {
        assert!(
            matches!(size, OpSize::S32 | OpSize::S64),
            "a bit scan of {size:?}"
        );
        let (d, s) = (dst.hw_enc(), src.hw_enc());
        let opcode = match end {
            BitEnd::Low => {
                self.emit_byte(0xF3);
                0xBC
            }
            BitEnd::High => 0xBD,
        };
        self.emit_rex_for_size(size, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, d, s);
    }

    /// The three-byte VEX prefix (Intel SDM vol. 2A, 2.3.5) of an instruction on general
    /// registers, 128-bit form. `map` is 2 for opcodes behind 0F 38 and 3 for 0F 3A, and `pp`
    /// stands for a prefix: 1 for 66, 2 for F3, 3 for F2.
    fn emit_vex(&mut self, map: u8, pp: u8, size: OpSize, reg: u8, vvvv: u8, rm: u8) {
        assert!(
            matches!(size, OpSize::S32 | OpSize::S64),
            "a bit instruction of {size:?}"
        );
        let clear_if = |high: bool, bit: u8| if high { 0 } else { bit };
        self.emit_byte(0xC4);
        self.emit_byte(clear_if(reg > 7, 0x80) | 0x40 | clear_if(rm > 7, 0x20) | map);
        let wide = if size == OpSize::S64 { 0x80 } else { 0 };
        self.emit_byte(wide | (!vvvv & 0xF) << 3 | pp);
    }

    /// `op dst, src` or `op dst, src, second`.
    pub fn encode_bits(
        &mut self,
        op: BitInst,
        size: OpSize,
        dst: Reg,
        src: Reg,
        second: Option<Reg>,
    ) {
        let (d, s) = (dst.hw_enc(), src.hw_enc());
        let second = || second.expect("the instruction has two operands").hw_enc();
        // The one-operand group of BMI1 is one opcode, with the operation in ModRM.reg and
        // the destination in VEX.vvvv.
        let group = |slash_n| (0xF3, 0, slash_n, d, s);
        let (opcode, pp, reg, vvvv, rm) = match op {
            BitInst::Popcnt | BitInst::Lzcnt => {
                assert!(
                    matches!(size, OpSize::S32 | OpSize::S64),
                    "a bit instruction of {size:?}"
                );
                self.emit_byte(0xF3);
                self.emit_rex_for_size(size, d, 0, s);
                self.emit_byte(0x0F);
                self.emit_byte(if op == BitInst::Popcnt { 0xB8 } else { 0xBD });
                self.emit_modrm(0b11, d, s);
                return;
            }
            BitInst::Andn => (0xF2, 0, d, s, second()),
            BitInst::Blsr => group(1),
            BitInst::Blsmsk => group(2),
            BitInst::Blsi => group(3),
            BitInst::Shlx => (0xF7, 1, d, second(), s),
            BitInst::Sarx => (0xF7, 2, d, second(), s),
            BitInst::Shrx => (0xF7, 3, d, second(), s),
        };
        self.emit_vex(2, pp, size, reg, vvvv, rm);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, reg, rm);
    }

    /// `rorx dst, src, imm`.
    pub fn encode_rorx(&mut self, size: OpSize, dst: Reg, src: Reg, imm: u8) {
        let (d, s) = (dst.hw_enc(), src.hw_enc());
        self.emit_vex(3, 3, size, d, 0, s);
        self.emit_byte(0xF0);
        self.emit_modrm(0b11, d, s);
        self.emit_byte(imm);
    }

    pub fn encode_imul3_rri(&mut self, size: OpSize, dst: Reg, src: Reg, imm: i32) {
        assert!(size != OpSize::S8, "IMUL has no byte form");
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, d, 0, s);
        if Self::fits_i8(imm) {
            self.emit_byte(0x6B);
            self.emit_modrm(0b11, d, s);
            self.emit_byte(imm as i8 as u8);
        } else {
            self.emit_byte(0x69);
            self.emit_modrm(0b11, d, s);
            self.emit_imm(size, imm);
        }
    }

    // ── CDQ / CQO / IDIV / DIV / NEG / NOT ───────────────────────────────

    pub fn encode_cdq(&mut self) {
        self.emit_byte(0x99);
    }

    pub fn encode_cqo(&mut self) {
        self.emit_rex(true, 0, 0, 0);
        self.emit_byte(0x99);
    }

    /// CWD: sign-extend AX to DX:AX (0x66 0x99).
    pub fn encode_cwd(&mut self) {
        self.emit_size_prefix(OpSize::S16);
        self.emit_byte(0x99);
    }

    fn encode_unary_group(&mut self, size: OpSize, slash_n: u8, src: Reg) {
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, 0, 0, s);
        self.emit_sized_opcode(size, 0xF7);
        self.emit_modrm(0b11, slash_n, s);
    }

    fn encode_incdec(&mut self, size: OpSize, slash_n: u8, dst: Reg) {
        let d = dst.hw_enc();
        self.emit_prefix_and_rex(size, 0, 0, d);
        self.emit_sized_opcode(size, 0xFF);
        self.emit_modrm(0b11, slash_n, d);
    }

    pub fn encode_idiv(&mut self, size: OpSize, src: Reg) {
        self.encode_unary_group(size, 7, src);
    }

    pub fn encode_div(&mut self, size: OpSize, src: Reg) {
        self.encode_unary_group(size, 6, src);
    }

    /// MUL r/m64 (F7 /4), IMUL r/m64 (F7 /5)
    pub fn encode_mul_wide(&mut self, signed: bool, src: Reg) {
        self.encode_unary_group(OpSize::S64, if signed { 5 } else { 4 }, src);
    }

    pub fn encode_neg(&mut self, size: OpSize, dst: Reg) {
        self.encode_unary_group(size, 3, dst);
    }

    pub fn encode_not(&mut self, size: OpSize, dst: Reg) {
        self.encode_unary_group(size, 2, dst);
    }

    /// INC r/m
    pub fn encode_inc(&mut self, size: OpSize, dst: Reg) {
        self.encode_incdec(size, 0, dst);
    }

    /// DEC r/m
    pub fn encode_dec(&mut self, size: OpSize, dst: Reg) {
        self.encode_incdec(size, 1, dst);
    }

    // ── MOVZX / MOVSX ─────────────────────────────────────────────────────

    /// Emit REX.W + 0F + opcode + ModRM for reg-reg zero/sign-extend.
    fn encode_0f_rr(&mut self, opcode: u8, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_rex(true, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, d, s);
    }

    pub fn encode_movzx_br(&mut self, dst: Reg, src: Reg) {
        self.encode_0f_rr(0xB6, dst, src);
    }

    pub fn encode_movsx_br(&mut self, dst: Reg, src: Reg) {
        self.encode_0f_rr(0xBE, dst, src);
    }

    pub fn encode_movzx_wr(&mut self, dst: Reg, src: Reg) {
        self.encode_0f_rr(0xB7, dst, src);
    }

    pub fn encode_movsx_wr(&mut self, dst: Reg, src: Reg) {
        self.encode_0f_rr(0xBF, dst, src);
    }

    /// REX.W + 0F + opcode with a memory operand.
    fn encode_0f_rm(&mut self, opcode: u8, dst: Reg, addr: &Addr) {
        let d = dst.hw_enc();
        let (idx, base) = Self::addr_regs(addr);
        self.emit_rex(true, d, idx, base);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_addr(d, addr);
    }

    /// `movzx r64, byte ptr [addr]`.
    pub fn encode_movzx_brm(&mut self, dst: Reg, addr: &Addr) {
        self.encode_0f_rm(0xB6, dst, addr);
    }

    /// `movzx r64, word ptr [addr]`.
    pub fn encode_movzx_wrm(&mut self, dst: Reg, addr: &Addr) {
        self.encode_0f_rm(0xB7, dst, addr);
    }

    /// `movsx r64, byte ptr [addr]`.
    pub fn encode_movsx_brm(&mut self, dst: Reg, addr: &Addr) {
        self.encode_0f_rm(0xBE, dst, addr);
    }

    /// `movsx r64, word ptr [addr]`.
    pub fn encode_movsx_wrm(&mut self, dst: Reg, addr: &Addr) {
        self.encode_0f_rm(0xBF, dst, addr);
    }

    pub fn encode_movsx_dr(&mut self, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_rex(true, d, 0, s);
        self.emit_byte(0x63);
        self.emit_modrm(0b11, d, s);
    }
}

impl AluOp {
    /// The `op r/m, r` opcode.
    fn mr_opcode(self) -> u8 {
        match self {
            AluOp::Add => 0x01,
            AluOp::Or => 0x09,
            AluOp::And => 0x21,
            AluOp::Sub => 0x29,
            AluOp::Xor => 0x31,
        }
    }

    /// The ModRM `/n` that selects this operation in the immediate group.
    fn imm_extension(self) -> u8 {
        match self {
            AluOp::Add => 0,
            AluOp::Or => 1,
            AluOp::And => 4,
            AluOp::Sub => 5,
            AluOp::Xor => 6,
        }
    }
}
