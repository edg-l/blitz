use super::*;
use crate::ir::vector::{FloatLanes, Lanes};
use crate::x86::inst::{SseBinary, SseShift};

/// An SSE opcode with what the VEX encoding has to be told of it.
#[derive(Clone, Copy)]
struct SseCode {
    /// The mandatory prefix.
    prefix: Option<u8>,
    /// Whether the opcode is behind `0F 38`, and not `0F`.
    second_map: bool,
    /// Whether a general register it names is 64 bits wide.
    wide_gpr: bool,
    opcode: u8,
    /// The register VEX.vvvv names: the first operand, which is the destination in the older
    /// encoding. `None` for an instruction that reads only one.
    first: Option<Reg>,
    /// 32-byte vectors, which only VEX has.
    ymm: bool,
}

impl SseCode {
    fn new(prefix: u8, opcode: u8) -> Self {
        Self {
            prefix: Some(prefix),
            second_map: false,
            wide_gpr: false,
            opcode,
            first: None,
            ymm: false,
        }
    }

    fn of(op: SseBinary) -> Self {
        Self {
            prefix: op.prefix(),
            second_map: op.is_in_second_map(),
            ..Self::new(0, op.opcode())
        }
    }

    fn after(self, first: Reg) -> Self {
        Self {
            first: Some(first),
            ..self
        }
    }

    fn ymm(self) -> Self {
        Self { ymm: true, ..self }
    }
}

/// Whether a scalar instruction between registers keeps the part of its destination above
/// what it computes, and so has the destination as its first operand.
fn merges(prefix: u8, opcode: u8) -> bool {
    matches!(prefix, 0xF2 | 0xF3)
        && matches!(
            opcode,
            0x10 | 0x2A | 0x51 | 0x58 | 0x59 | 0x5A | 0x5C | 0x5D | 0x5E | 0x5F
        )
}

impl Encoder {
    // ── SSE FP helpers ────────────────────────────────────────────────────

    /// Everything up to the ModRM byte, in the VEX encoding (Intel SDM vol. 2A, 2.3) where
    /// the function has 32-byte vectors. The older encoding leaves the upper half of its
    /// destination, and waits for it.
    fn emit_sse_opcode(&mut self, code: SseCode, reg: u8, index: u8, base: u8) {
        if !(self.has_ymm || code.ymm) {
            if let Some(prefix) = code.prefix {
                self.emit_byte(prefix);
            }
            self.maybe_emit_rex(code.wide_gpr, reg, index, base);
            self.emit_byte(0x0F);
            if code.second_map {
                self.emit_byte(0x38);
            }
            self.emit_byte(code.opcode);
            return;
        }
        let clear_if = |high: bool, bit: u8| if high { 0 } else { bit };
        let pp = match code.prefix {
            None => 0,
            Some(0x66) => 1,
            Some(0xF3) => 2,
            Some(0xF2) => 3,
            Some(other) => unreachable!("{other:#x} is no mandatory prefix"),
        };
        let first = code.first.map_or(0, |r| r.hw_enc());
        let rest = (!first & 0xF) << 3 | u8::from(code.ymm) << 2 | pp;
        let r = clear_if(reg > 7, 0x80);
        if index > 7 || base > 7 || code.wide_gpr || code.second_map {
            let map = if code.second_map { 2 } else { 1 };
            self.emit_byte(0xC4);
            self.emit_byte(r | clear_if(index > 7, 0x40) | clear_if(base > 7, 0x20) | map);
            self.emit_byte(u8::from(code.wide_gpr) << 7 | rest);
        } else {
            self.emit_byte(0xC5);
            self.emit_byte(r | rest);
        }
        self.emit_byte(code.opcode);
    }

    fn emit_sse_registers(&mut self, code: SseCode, reg: u8, rm: u8) {
        self.emit_sse_opcode(code, reg, 0, rm);
        self.emit_modrm(0b11, reg, rm);
    }

    fn emit_sse_memory(&mut self, code: SseCode, reg: Reg, addr: &Addr) {
        let (index, base) = Self::addr_regs(addr);
        self.emit_sse_opcode(code, reg.hw_enc(), index, base);
        self.emit_addr(reg.hw_enc(), addr);
    }

    /// Emit a 2-byte SSE mandatory prefix + 0F opcode + ModRM for reg-reg.
    /// `prefix` is 0xF2 (SD) or 0xF3 (SS), or 0x66 (packed/UCOMISD).
    /// `opcode` is the second byte after 0x0F.
    fn encode_sse_rr(&mut self, prefix: u8, opcode: u8, dst: Reg, src: Reg) {
        let mut code = SseCode::new(prefix, opcode);
        if merges(prefix, opcode) {
            code = code.after(dst);
        }
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
    }

    /// Emit SSE load: prefix + REX + 0F opcode + addr.
    fn encode_sse_rm(&mut self, prefix: u8, opcode: u8, dst: Reg, addr: &Addr) {
        let mut code = SseCode::new(prefix, opcode);
        // `movss` and `movsd` from memory clear what is above.
        if opcode != 0x10 && merges(prefix, opcode) {
            code = code.after(dst);
        }
        self.emit_sse_memory(code, dst, addr);
    }

    /// Emit SSE store: prefix + REX + 0F opcode + addr (src in reg field).
    fn encode_sse_mr(&mut self, prefix: u8, opcode: u8, addr: &Addr, src: Reg) {
        self.emit_sse_memory(SseCode::new(prefix, opcode), src, addr);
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
    /// mandatory prefix. In a function with 32-byte vectors any register may hold one, and
    /// the move takes the whole of it.
    pub fn encode_movaps_rr(&mut self, dst: Reg, src: Reg) {
        let code = SseCode {
            prefix: None,
            ymm: self.has_ymm,
            ..SseCode::new(0, 0x28)
        };
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
    }

    /// `psll`/`psrl`/`psra` by an immediate: `66 0F 71|72|73 /n ib`, the opcode
    /// naming the lane width and the ModRM reg field the direction.
    pub fn encode_sse_shift_imm(&mut self, op: SseShift, lanes: Lanes, dst: Reg, imm: u8) {
        self.emit_shift_imm(op, lanes, dst, dst, imm, false);
    }

    pub fn encode_ymm_shift_imm(
        &mut self,
        op: SseShift,
        lanes: Lanes,
        dst: Reg,
        src: Reg,
        imm: u8,
    ) {
        self.emit_shift_imm(op, lanes, dst, src, imm, true);
    }

    fn emit_shift_imm(
        &mut self,
        op: SseShift,
        lanes: Lanes,
        dst: Reg,
        src: Reg,
        imm: u8,
        ymm: bool,
    ) {
        let opcode = match (lanes, op) {
            (Lanes::I16x8, _) => 0x71,
            (Lanes::I32x4, _) => 0x72,
            (Lanes::I64x2, SseShift::Left | SseShift::RightLogical) => 0x73,
            _ => unreachable!("SSE2 has no {op:?} shift for {lanes:?}"),
        };
        let code = SseCode {
            ymm,
            ..SseCode::new(0x66, opcode).after(dst)
        };
        self.emit_sse_registers(code, op.modrm_ext(), src.hw_enc());
        self.emit_byte(imm);
    }

    /// A two-register SSE op: `[prefix] 0F op /r [ib]`.
    pub fn encode_sse_binary(&mut self, op: SseBinary, dst: Reg, src: Reg) {
        let code = SseCode::of(op).after(dst);
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
        if let Some(imm) = op.imm() {
            self.emit_byte(imm);
        }
    }

    /// `op dst, a, b` on 32-byte vectors.
    pub fn encode_ymm_binary(&mut self, op: SseBinary, dst: Reg, a: Reg, b: Reg) {
        let code = SseCode::of(op).after(a).ymm();
        self.emit_sse_registers(code, dst.hw_enc(), b.hw_enc());
        if let Some(imm) = op.imm() {
            self.emit_byte(imm);
        }
    }

    /// `vpshufd ymm, ymm, imm`.
    pub fn encode_ymm_pshufd(&mut self, dst: Reg, src: Reg, imm: u8) {
        let code = SseCode::new(0x66, 0x70).ymm();
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
        self.emit_byte(imm);
    }

    /// `vpbroadcast{b,w,d,q} ymm, xmm`.
    pub fn encode_ymm_broadcast(&mut self, lanes: Lanes, dst: Reg, src: Reg) {
        let opcode = match lanes {
            Lanes::I8x16 => 0x78,
            Lanes::I16x8 => 0x79,
            Lanes::I32x4 => 0x58,
            Lanes::I64x2 => 0x59,
        };
        let code = SseCode {
            second_map: true,
            ..SseCode::new(0x66, opcode).ymm()
        };
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
    }

    /// `vcvtdq2ps ymm, ymm`.
    pub fn encode_ymm_ints_to_floats(&mut self, dst: Reg, src: Reg) {
        let code = SseCode {
            prefix: None,
            ..SseCode::new(0, 0x5B).ymm()
        };
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
    }

    /// `vmovdqu ymm, m256`.
    pub fn encode_ymm_load(&mut self, dst: Reg, addr: &Addr) {
        self.emit_sse_memory(SseCode::new(0xF3, 0x6F).ymm(), dst, addr);
    }

    /// `vmovdqu m256, ymm`.
    pub fn encode_ymm_store(&mut self, addr: &Addr, src: Reg) {
        self.emit_sse_memory(SseCode::new(0xF3, 0x7F).ymm(), src, addr);
    }

    /// `vmovdqa xmm, xmm`, which clears the upper half.
    pub fn encode_ymm_low(&mut self, dst: Reg, src: Reg) {
        assert!(self.has_ymm, "the older encoding leaves the upper half");
        self.encode_sse_rr(0x66, 0x6F, dst, src);
    }

    /// `vinserti128 ymm, low, high, 1`: `VEX.256.66.0F3A.W0 38 /r ib`.
    pub fn encode_ymm_join(&mut self, dst: Reg, low: Reg, high: Reg) {
        self.emit_third_map(0x38, dst.hw_enc(), low.hw_enc(), high.hw_enc());
    }

    /// `vextracti128 xmm, ymm, 1`: `VEX.256.66.0F3A.W0 39 /r ib`, with the source in ModRM.reg.
    pub fn encode_ymm_high(&mut self, dst: Reg, src: Reg) {
        self.emit_third_map(0x39, src.hw_enc(), 0, dst.hw_enc());
    }

    /// An instruction behind `0F 3A` on 32-byte vectors, with 1 for its immediate.
    fn emit_third_map(&mut self, opcode: u8, reg: u8, first: u8, rm: u8) {
        let clear_if = |high: bool, bit: u8| if high { 0 } else { bit };
        self.emit_byte(0xC4);
        self.emit_byte(clear_if(reg > 7, 0x80) | 0x40 | clear_if(rm > 7, 0x20) | 3);
        self.emit_byte((!first & 0xF) << 3 | 0b101);
        self.emit_byte(opcode);
        self.emit_modrm(0b11, reg, rm);
        self.emit_byte(1);
    }

    /// `vbroadcasti128 ymm, [rip + symbol]`: `VEX.256.66.0F38.W0 5A /r`.
    pub fn encode_ymm_twice_rip(&mut self, dst: Reg, symbol: &str) {
        let code = SseCode {
            second_map: true,
            ..SseCode::new(0x66, 0x5A).ymm()
        };
        self.emit_sse_opcode(code, dst.hw_enc(), 0, 0);
        self.emit_modrm(0b00, dst.hw_enc(), 5);
        self.emit_symbol(RelocKind::PC32, symbol);
    }

    /// `vzeroupper`: `VEX.128.0F 77`.
    pub fn encode_zero_upper(&mut self) {
        self.emit_byte(0xC5);
        self.emit_byte(0xF8);
        self.emit_byte(0x77);
    }

    /// `pshufd xmm, xmm, imm`: `66 0F 70 /r ib`.
    pub fn encode_pshufd(&mut self, dst: Reg, src: Reg, imm: u8) {
        self.encode_sse_rr(0x66, 0x70, dst, src);
        self.emit_byte(imm);
    }

    /// `cvtdq2ps xmm, xmm`: `0F 5B /r`. `cvtdq2pd xmm, xmm`: `F3 0F E6 /r`.
    pub fn encode_ints_to_floats(&mut self, dst: Reg, src: Reg, to: FloatLanes) {
        let code = match to {
            FloatLanes::F64x2 => SseCode::new(0xF3, 0xE6),
            FloatLanes::F32x4 => SseCode {
                prefix: None,
                ..SseCode::new(0, 0x5B)
            },
        };
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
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
        self.emit_sse_opcode(SseCode::new(0xF3, 0x6F), dst.hw_enc(), 0, 0);
        self.emit_modrm(0b00, dst.hw_enc(), 5);
        self.emit_symbol(RelocKind::PC32, symbol);
    }

    /// `pxor xmm, xmm`: `66 0F EF /r`. Of the whole register in a function with 32-byte
    /// vectors, as [`Self::encode_movaps_rr`]: three of them swap two registers.
    pub fn encode_pxor_rr(&mut self, dst: Reg, src: Reg) {
        let code = SseCode {
            ymm: self.has_ymm,
            ..SseCode::new(0x66, 0xEF).after(dst)
        };
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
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
        self.encode_sse_rr_w(0x66, 0x6E, dst, src);
    }

    /// MOVQ r/m64, xmm — move 64-bit value from XMM into GPR.
    /// Encoding: 66 REX.W 0F 7E /r  (reg field = xmm, rm = gpr)
    pub fn encode_movq_from_xmm(&mut self, dst: Reg, src: Reg) {
        self.encode_sse_rr_w(0x66, 0x7E, src, dst);
    }

    /// Emit SSE conversion with REX.W prefix: mandatory_prefix + REX.W + 0F + opcode + ModRM.
    fn encode_sse_rr_w(&mut self, prefix: u8, opcode: u8, dst: Reg, src: Reg) {
        let mut code = SseCode {
            wide_gpr: true,
            ..SseCode::new(prefix, opcode)
        };
        if merges(prefix, opcode) {
            code = code.after(dst);
        }
        self.emit_sse_registers(code, dst.hw_enc(), src.hw_enc());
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
        let code = SseCode {
            prefix: None,
            ..SseCode::new(0, 0x2E)
        };
        self.emit_sse_registers(code, src1.hw_enc(), src2.hw_enc());
    }
}
