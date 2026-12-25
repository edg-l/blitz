use super::*;

impl Encoder {
    // ── LEA ───────────────────────────────────────────────────────────────

    pub fn encode_lea(&mut self, size: OpSize, dst: Reg, addr: &Addr) {
        assert!(size != OpSize::S8, "LEA has no byte form");
        let d = dst.hw_enc();
        self.emit_prefix_and_rex_mem(size, d, addr);
        self.emit_byte(0x8D);
        self.emit_addr(d, addr);
    }

    // ── LEA RIP-relative ───────────────────────────────────────────────────

    /// LEA dst, [RIP + disp32] with a PC32 relocation for `symbol`.
    /// Encoding: REX.W 8D /r (mod=00, rm=5 = RIP-relative).
    pub fn encode_lea_rip_relative(&mut self, dst: Reg, symbol: &str) {
        let d = dst.hw_enc();
        // REX.W prefix (64-bit operand)
        self.emit_rex(true, d, 0, 0);
        // Opcode: LEA
        self.emit_byte(0x8D);
        // ModRM: mod=00, reg=dst, rm=5 (RIP-relative addressing)
        self.emit_modrm(0b00, d, 5);
        self.emit_symbol(RelocKind::PC32, symbol);
    }

    /// MOV dst, [RIP + disp32] with a REX_GOTPCRELX relocation for `symbol`. The linker makes
    /// it `lea dst, [RIP + symbol]` where the symbol is in what it links (System V AMD64 ABI,
    /// section B.2).
    pub fn encode_load_got_entry(&mut self, dst: Reg, symbol: &str) {
        let d = dst.hw_enc();
        self.emit_rex(true, d, 0, 0);
        self.emit_byte(0x8B);
        self.emit_modrm(0b00, d, 5);
        self.emit_symbol(RelocKind::RexGotPcRelX, symbol);
    }

    // ── Thread-local variables ─────────────────────────────────────────────

    /// MOV dst, FS:[0]. Encoding: 64 REX.W 8B /r with a SIB byte that has neither a base nor
    /// an index, since the short form of an absolute address is relative to RIP.
    pub fn encode_load_thread_pointer(&mut self, dst: Reg) {
        let d = dst.hw_enc();
        self.emit_byte(0x64);
        self.emit_rex(true, d, 0, 0);
        self.emit_byte(0x8B);
        self.emit_modrm(0b00, d, 4);
        self.emit_byte(0x25);
        self.emit_le32(0);
    }

    /// LEA dst, [dst + disp32] with a TPOFF32 relocation for `symbol`.
    pub fn encode_lea_thread_local(&mut self, dst: Reg, symbol: &str) {
        let d = dst.hw_enc();
        self.emit_rex(true, d, 0, d);
        self.emit_byte(0x8D);
        self.emit_modrm(0b10, d, d);
        if d & 7 == Reg::RSP.hw_enc() {
            self.emit_byte(0x24); // SIB: that base alone.
        }
        self.relocations.push(Reloc {
            offset: self.buf.len(),
            kind: RelocKind::TpOff32,
            symbol: symbol.to_string(),
            addend: 0,
        });
        self.emit_le32(0);
    }

    /// MOV dst, [RIP + disp32] with a GOTTPOFF relocation for `symbol`. The linker makes it
    /// `mov dst, imm32` when the program defines the variable.
    pub fn encode_load_thread_offset(&mut self, dst: Reg, symbol: &str) {
        let d = dst.hw_enc();
        self.emit_rex(true, d, 0, 0);
        self.emit_byte(0x8B);
        self.emit_modrm(0b00, d, 5);
        self.emit_symbol(RelocKind::GotTpOff, symbol);
    }

    /// The call for the address of a thread-local variable, `lea rdi, [RIP + symbol@tlsgd]` and
    /// `call __tls_get_addr`. The linker writes shorter code over the two where it can, and the
    /// prefixes make the 16 bytes that this needs (ELF Handling for Thread-Local Storage,
    /// section 4.1).
    pub fn encode_call_thread_local(&mut self, symbol: &str) {
        for byte in [0x66, 0x48, 0x8D, 0x3D] {
            self.emit_byte(byte);
        }
        self.emit_symbol(RelocKind::TlsGd, symbol);
        for byte in [0x66, 0x66, 0x48, 0xE8] {
            self.emit_byte(byte);
        }
        self.emit_symbol(RelocKind::PLT32, "__tls_get_addr");
    }

    // ── PUSH / POP ────────────────────────────────────────────────────────

    pub fn encode_push(&mut self, src: Reg) {
        let s = src.hw_enc();
        self.maybe_emit_rex(false, 0, 0, s);
        self.emit_byte(0x50 | (s & 7));
    }

    /// PUSH r/m64 (FF /6), whose operand is 64 bits without REX.W.
    pub fn encode_push_m(&mut self, addr: &Addr) {
        self.emit_prefix_and_rex_mem(OpSize::S32, 6, addr);
        self.emit_byte(0xFF);
        self.emit_addr(6, addr);
    }

    pub fn encode_pop(&mut self, dst: Reg) {
        let d = dst.hw_enc();
        self.maybe_emit_rex(false, 0, 0, d);
        self.emit_byte(0x58 | (d & 7));
    }

    // ── CALL ──────────────────────────────────────────────────────────────

    pub fn encode_call_direct(&mut self, target: &str) {
        // E8 + rel32 (filled with relocation)
        self.emit_byte(0xE8);
        self.emit_symbol(RelocKind::PLT32, target);
    }

    /// `E9 + rel32`, the same PLT32 relocation a call uses.
    ///
    /// The caller emits this *after* the epilogue, so RSP is back on the return
    /// address the original `call` pushed and the callee returns straight past
    /// this function.
    pub fn encode_jmp_direct(&mut self, target: &str) {
        self.emit_byte(0xE9);
        self.emit_symbol(RelocKind::PLT32, target);
    }

    pub fn encode_call_indirect(&mut self, target: Reg) {
        // FF /2
        self.emit_to_address_in(target, 2);
    }

    pub fn encode_jmp_indirect(&mut self, target: Reg) {
        // FF /4
        self.emit_to_address_in(target, 4);
    }

    /// Jumps to the address held in memory at `addr`.
    pub fn encode_jmp_mem(&mut self, addr: &Addr) {
        // FF /4, which is 64 bits wide without a REX.W
        self.emit_prefix_and_rex_mem(OpSize::S32, 4, addr);
        self.emit_byte(0xFF);
        self.emit_addr(4, addr);
    }

    fn emit_to_address_in(&mut self, target: Reg, opcode_extension: u8) {
        let t = target.hw_enc();
        self.maybe_emit_rex(false, 0, 0, t);
        self.emit_byte(0xFF);
        self.emit_modrm(0b11, opcode_extension, t);
    }

    // ── RET ───────────────────────────────────────────────────────────────

    pub fn encode_ret(&mut self) {
        self.emit_byte(0xC3);
    }

    // ── JMP ───────────────────────────────────────────────────────────────

    pub fn encode_jmp(&mut self, target: LabelId) {
        // Near form: E9 rel32
        self.emit_byte(0xE9);
        self.emit_label(FixupKind::Rel32, target);
    }

    /// Short (rel8) form: EB cb
    pub fn encode_jmp_short(&mut self, target: LabelId) {
        self.emit_byte(0xEB);
        self.emit_label(FixupKind::Rel8, target);
    }

    // ── Jcc ───────────────────────────────────────────────────────────────

    pub fn encode_jcc(&mut self, cc: CondCode, target: LabelId) {
        let tttn = Self::cc_byte(cc);
        // Near form: 0F 80+cc + rel32
        self.emit_byte(0x0F);
        self.emit_byte(0x80 | tttn);
        self.emit_label(FixupKind::Rel32, target);
    }

    /// Short (rel8) form: 7x cb
    pub fn encode_jcc_short(&mut self, cc: CondCode, target: LabelId) {
        let tttn = Self::cc_byte(cc);
        self.emit_byte(0x70 | tttn);
        self.emit_label(FixupKind::Rel8, target);
    }

    // ── SETCC / CMOV ──────────────────────────────────────────────────────

    pub fn encode_setcc(&mut self, cc: CondCode, dst: Reg) {
        let tttn = Self::cc_byte(cc);
        let d = dst.hw_enc();
        self.emit_rex_for_size(OpSize::S8, 0, 0, d);
        self.emit_byte(0x0F);
        self.emit_byte(0x90 | tttn);
        self.emit_modrm(0b11, 0, d);
    }

    pub fn encode_cmov(&mut self, size: OpSize, cc: CondCode, dst: Reg, src: Reg) {
        assert!(size != OpSize::S8, "CMOV has no byte form");
        let tttn = Self::cc_byte(cc);
        let d = dst.hw_enc();
        let s = src.hw_enc();
        self.emit_prefix_and_rex(size, d, 0, s);
        self.emit_byte(0x0F);
        self.emit_byte(0x40 | tttn);
        self.emit_modrm(0b11, d, s);
    }

    // ── NOP ───────────────────────────────────────────────────────────────

    /// The multi-byte forms Intel recommends (SDM vol. 2, NOP), the longest first.
    pub fn encode_nop(&mut self, size: u8) {
        const FORMS: [&[u8]; 9] = [
            &[0x90],
            &[0x66, 0x90],
            &[0x0F, 0x1F, 0x00],
            &[0x0F, 0x1F, 0x40, 0x00],
            &[0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
            &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        ];
        let mut left = usize::from(size);
        while left > 0 {
            let form = FORMS[left.min(FORMS.len()) - 1];
            self.buf.extend_from_slice(form);
            left -= form.len();
        }
    }
}
