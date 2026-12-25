use super::*;
use crate::ir::vector::FloatLanes;

impl Encoder {
    // ── SSE FP helpers ────────────────────────────────────────────────────

    /// Emit a 2-byte SSE mandatory prefix + 0F opcode + ModRM for reg-reg.
    /// `prefix` is 0xF2 (SD) or 0xF3 (SS), or 0x66 (packed/UCOMISD).
    /// `opcode` is the second byte after 0x0F.
    fn encode_sse_rr(&mut self, prefix: u8, opcode: u8, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_byte(prefix);
        self.maybe_emit_rex(false, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, d, s);
    }

    /// Emit SSE load: prefix + REX + 0F opcode + addr.
    fn encode_sse_rm(&mut self, prefix: u8, opcode: u8, dst: Reg, addr: &Addr) {
        let d = dst.hw_enc();
        let (idx, base) = Self::addr_regs(addr);
        self.emit_byte(prefix);
        self.maybe_emit_rex(false, d, idx, base);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_addr(d, addr);
    }

    /// Emit SSE store: prefix + REX + 0F opcode + addr (src in reg field).
    fn encode_sse_mr(&mut self, prefix: u8, opcode: u8, addr: &Addr, src: Reg) {
        let s = src.hw_enc();
        let (idx, base) = Self::addr_regs(addr);
        self.emit_byte(prefix);
        self.maybe_emit_rex(false, s, idx, base);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_addr(s, addr);
    }

    pub fn encode_movsd_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF2, 0x10, dst, src);
    }

    pub fn encode_movsd_rm(&mut self, dst: Reg, addr: &Addr) {
        self.encode_sse_rm(0xF2, 0x10, dst, addr);
    }

    pub fn encode_movsd_mr(&mut self, addr: &Addr, src: Reg) {
        self.encode_sse_mr(0xF2, 0x11, addr, src);
    }

    /// `movdqu` -- 16 bytes to or from an XMM register, no alignment required.
    ///
    /// The aligned form (`movdqa`) is the same speed on every core this backend
    /// targets and faults on a misaligned address, which a C frontend cannot
    /// rule out for a stack array.
    pub fn encode_movdqu_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x6F, dst, src);
    }

    pub fn encode_movdqu_rm(&mut self, dst: Reg, addr: &Addr) {
        self.encode_sse_rm(0xF3, 0x6F, dst, addr);
    }

    pub fn encode_movdqu_mr(&mut self, addr: &Addr, src: Reg) {
        self.encode_sse_mr(0xF3, 0x7F, addr, src);
    }

    /// `movaps xmm, xmm`: `0F 28 /r`, the one register move here with no
    /// mandatory prefix.
    pub fn encode_movaps_rr(&mut self, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.maybe_emit_rex(false, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(0x28);
        self.emit_modrm(0b11, d, s);
    }

    /// `psll`/`psrl`/`psra` by an immediate: `66 0F 71|72|73 /n ib`, the opcode
    /// naming the lane width and the ModRM reg field the direction.
    pub fn encode_sse_shift_imm(
        &mut self,
        op: crate::x86::inst::SseShift,
        lanes: crate::ir::vector::Lanes,
        dst: Reg,
        imm: u8,
    ) {
        use crate::ir::vector::Lanes;
        use crate::x86::inst::SseShift;
        let opcode = match (lanes, op) {
            (Lanes::I16x8, _) => 0x71,
            (Lanes::I32x4, _) => 0x72,
            (Lanes::I64x2, SseShift::Left | SseShift::RightLogical) => 0x73,
            _ => unreachable!("SSE2 has no {op:?} shift for {lanes:?}"),
        };
        let d = dst.hw_enc();
        self.emit_byte(0x66);
        self.maybe_emit_rex(false, 0, 0, d);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, op.modrm_ext(), d);
        self.emit_byte(imm);
    }

    /// A two-register SSE op: `[prefix] 0F op /r [ib]`.
    pub fn encode_sse_binary(&mut self, op: crate::x86::inst::SseBinary, dst: Reg, src: Reg) {
        let (d, s) = (dst.hw_enc(), src.hw_enc());
        if let Some(prefix) = op.prefix() {
            self.emit_byte(prefix);
        }
        self.maybe_emit_rex(false, d, 0, s);
        self.emit_byte(0x0F);
        if op.is_in_second_map() {
            self.emit_byte(0x38);
        }
        self.emit_byte(op.opcode());
        self.emit_modrm(0b11, d, s);
        if let Some(imm) = op.imm() {
            self.emit_byte(imm);
        }
    }

    /// `pshufd xmm, xmm, imm`: `66 0F 70 /r ib`.
    pub fn encode_pshufd(&mut self, dst: Reg, src: Reg, imm: u8) {
        self.encode_sse_rr(0x66, 0x70, dst, src);
        self.emit_byte(imm);
    }

    /// `cvtdq2ps xmm, xmm`: `0F 5B /r`. `cvtdq2pd xmm, xmm`: `F3 0F E6 /r`.
    pub fn encode_ints_to_floats(&mut self, dst: Reg, src: Reg, to: FloatLanes) {
        match to {
            FloatLanes::F64x2 => self.encode_sse_rr(0xF3, 0xE6, dst, src),
            FloatLanes::F32x4 => {
                let (d, s) = (dst.hw_enc(), src.hw_enc());
                self.maybe_emit_rex(false, d, 0, s);
                self.emit_byte(0x0F);
                self.emit_byte(0x5B);
                self.emit_modrm(0b11, d, s);
            }
        }
    }

    /// `movd xmm, r32`: `66 0F 6E /r`, reg = xmm, rm = gpr.
    pub fn encode_movd_to_xmm(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0x66, 0x6E, dst, src);
    }

    /// `movd r32, xmm`: `66 0F 7E /r`, reg = xmm, rm = gpr.
    pub fn encode_movd_from_xmm(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0x66, 0x7E, src, dst);
    }

    /// `movdqu xmm, [rip + symbol]`: `F3 0F 6F /r` with ModRM rm=101 and a
    /// PC-relative displacement the linker fills.
    pub fn encode_movdqu_rip(&mut self, dst: Reg, symbol: &str) {
        let d = dst.hw_enc();
        self.emit_byte(0xF3);
        self.maybe_emit_rex(false, d, 0, 0);
        self.emit_byte(0x0F);
        self.emit_byte(0x6F);
        self.emit_modrm(0b00, d, 5);
        self.emit_symbol(RelocKind::PC32, symbol);
    }

    /// `pxor xmm, xmm`: `66 0F EF /r`.
    pub fn encode_pxor_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0x66, 0xEF, dst, src);
    }

    pub fn encode_movss_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x10, dst, src);
    }

    pub fn encode_movss_rm(&mut self, dst: Reg, addr: &Addr) {
        self.encode_sse_rm(0xF3, 0x10, dst, addr);
    }

    pub fn encode_movss_mr(&mut self, addr: &Addr, src: Reg) {
        self.encode_sse_mr(0xF3, 0x11, addr, src);
    }

    /// `addsd`, `subsd`, `mulsd`, `divsd` and their `ss` forms, from memory.
    pub fn encode_float_rm(&mut self, op: FloatOp, double: bool, dst: Reg, addr: &Addr) {
        let prefix = if double { 0xF2 } else { 0xF3 };
        let opcode = float_opcode(op);
        self.encode_sse_rm(prefix, opcode, dst, addr);
    }

    pub fn encode_addsd_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF2, 0x58, dst, src);
    }

    pub fn encode_subsd_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF2, 0x5C, dst, src);
    }

    pub fn encode_mulsd_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF2, 0x59, dst, src);
    }

    pub fn encode_divsd_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF2, 0x5E, dst, src);
    }

    pub fn encode_sqrtsd_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF2, 0x51, dst, src);
    }

    pub fn encode_addss_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x58, dst, src);
    }

    pub fn encode_subss_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x5C, dst, src);
    }

    pub fn encode_mulss_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x59, dst, src);
    }

    pub fn encode_divss_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x5E, dst, src);
    }

    pub fn encode_sqrtss_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x51, dst, src);
    }

    pub fn encode_ucomisd_rr(&mut self, src1: Reg, src2: Reg) {
        // 66 0F 2E /r
        self.encode_sse_rr(0x66, 0x2E, src1, src2);
    }

    /// MOVQ xmm, r/m64 — move 64-bit integer from GPR into the low 64 bits of XMM.
    /// Encoding: 66 REX.W 0F 6E /r  (reg field = xmm, rm = gpr)
    pub fn encode_movq_to_xmm(&mut self, dst: Reg, src: Reg) {
        let d = dst.hw_enc(); // XMM register
        let s = src.hw_enc(); // GPR
        self.emit_byte(0x66);
        self.emit_rex(true, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(0x6E);
        self.emit_modrm(0b11, d, s);
    }

    /// MOVQ r/m64, xmm — move 64-bit value from XMM into GPR.
    /// Encoding: 66 REX.W 0F 7E /r  (reg field = xmm, rm = gpr)
    pub fn encode_movq_from_xmm(&mut self, dst: Reg, src: Reg) {
        let d = dst.hw_enc(); // GPR
        let s = src.hw_enc(); // XMM register
        self.emit_byte(0x66);
        self.emit_rex(true, s, 0, d);
        self.emit_byte(0x0F);
        self.emit_byte(0x7E);
        self.emit_modrm(0b11, s, d);
    }

    /// Emit SSE conversion with REX.W prefix: mandatory_prefix + REX.W + 0F + opcode + ModRM.
    fn encode_sse_rr_w(&mut self, prefix: u8, opcode: u8, dst: Reg, src: Reg) {
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_byte(prefix);
        self.emit_rex(true, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, d, s);
    }

    /// cvtsi2sd: F2 0F 2A /r (GPR -> XMM, int -> f64)
    /// `size` selects the source width: `S64` emits the REX.W form, anything
    /// else the 32-bit form. Narrower sources must be sign-extended by isel;
    /// the instruction has no 8- or 16-bit encoding.
    pub fn encode_cvtsi2sd_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        match size {
            OpSize::S64 => self.encode_sse_rr_w(0xF2, 0x2A, dst, src),
            _ => self.encode_sse_rr(0xF2, 0x2A, dst, src),
        }
    }

    /// cvtsi2ss: F3 0F 2A /r (GPR -> XMM, int -> f32). See `encode_cvtsi2sd_rr`.
    pub fn encode_cvtsi2ss_rr(&mut self, size: OpSize, dst: Reg, src: Reg) {
        match size {
            OpSize::S64 => self.encode_sse_rr_w(0xF3, 0x2A, dst, src),
            _ => self.encode_sse_rr(0xF3, 0x2A, dst, src),
        }
    }

    /// cvttsd2si: F2 0F 2C /r (XMM -> GPR, f64 -> int truncation)
    pub fn encode_cvttsd2si_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr_w(0xF2, 0x2C, dst, src);
    }

    /// cvttss2si: F3 0F 2C /r (XMM -> GPR, f32 -> int truncation)
    pub fn encode_cvttss2si_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr_w(0xF3, 0x2C, dst, src);
    }

    /// cvtsd2ss: F2 0F 5A /r (XMM -> XMM, f64 -> f32)
    pub fn encode_cvtsd2ss_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF2, 0x5A, dst, src);
    }

    /// cvtss2sd: F3 0F 5A /r (XMM -> XMM, f32 -> f64)
    pub fn encode_cvtss2sd_rr(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr(0xF3, 0x5A, dst, src);
    }

    pub fn encode_ucomiss_rr(&mut self, src1: Reg, src2: Reg) {
        // 0F 2E /r (no mandatory prefix)
        let d = src1.hw_enc();
        let s = src2.hw_enc();
        self.maybe_emit_rex(false, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(0x2E);
        self.emit_modrm(0b11, d, s);
    }
}
