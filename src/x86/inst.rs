use std::iter;
use std::sync::Arc;

use crate::egraph::extract::VReg;
use crate::ir::condcode::CondCode;
use crate::ir::machine_code::MachineCode;
use crate::ir::op::{BitEnd, BitInst};
use crate::ir::types::Type;
use crate::ir::vector::{FloatCmp, FloatLanes, FloatOp, IntExtreme, Lanes};

use super::abi::SCRATCH_GPR;
use super::addr::Addr;
use super::reg::Reg;
use crate::ir::call_conv::CallConv;

pub type LabelId = u32;
pub type Symbol = String;

/// A two-register SSE instruction, `dst = dst op src`: `66 0F op /r` for the
/// SSE2 integer ops and the ones on doubles, and no prefix for those on floats of 32 bits.
/// `shufps` and the comparisons carry an immediate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseBinary {
    Padd(Lanes),
    Psub(Lanes),
    Pmullw,
    Pand,
    Por,
    Pxor,
    Psadbw,
    Punpckl(Lanes),
    Pmaddwd,
    /// `punpckh{bw,wd,dq,qdq}`: interleave the two operands' high halves.
    Punpckh(Lanes),
    /// `shufps dst, src, imm`: lanes 0 and 1 from `dst`, 2 and 3 from `src`,
    /// each picked by two bits of `imm`.
    Shufps(u8),
    /// `packuswb` for 16-bit lanes, `packssdw` for 32-bit ones.
    Pack(Lanes),
    Pmuludq,
    Pcmpeq(Lanes),
    /// `pcmpgt{b,w,d}`: all ones where `dst` is greater, signed.
    Pcmpgt(Lanes),
    Pandn,
    Float(FloatOp, FloatLanes),
    FloatCmp(FloatCmp, FloatLanes),
    Extreme(IntExtreme, Lanes),
    Pmulld,
}

impl SseBinary {
    /// The mandatory prefix before `0F`, if any.
    pub fn prefix(self) -> Option<u8> {
        match self {
            SseBinary::Shufps(_)
            | SseBinary::Float(_, FloatLanes::F32x4)
            | SseBinary::FloatCmp(_, FloatLanes::F32x4) => None,
            _ => Some(0x66),
        }
    }

    /// The immediate after the ModRM byte, if any.
    pub fn imm(self) -> Option<u8> {
        match self {
            SseBinary::Shufps(imm) => Some(imm),
            SseBinary::FloatCmp(cmp, _) => Some(cmp.predicate().0),
            _ => None,
        }
    }

    /// Whether the opcode is behind `0F 38`, as SSE4.1's are, and not `0F`.
    pub fn is_in_second_map(self) -> bool {
        match self {
            SseBinary::Pmulld => true,
            SseBinary::Extreme(which, lanes) => !which.is_in_sse2(lanes),
            _ => false,
        }
    }

    /// The opcode byte after `0F` or `0F 38`.
    pub fn opcode(self) -> u8 {
        match self {
            SseBinary::Pmulld => 0x40,
            SseBinary::Extreme(which, lanes) => extreme_opcode(which, lanes),
            SseBinary::Padd(Lanes::I8x16) => 0xFC,
            SseBinary::Padd(Lanes::I16x8) => 0xFD,
            SseBinary::Padd(Lanes::I32x4) => 0xFE,
            SseBinary::Padd(Lanes::I64x2) => 0xD4,
            SseBinary::Psub(Lanes::I8x16) => 0xF8,
            SseBinary::Psub(Lanes::I16x8) => 0xF9,
            SseBinary::Psub(Lanes::I32x4) => 0xFA,
            SseBinary::Psub(Lanes::I64x2) => 0xFB,
            SseBinary::Pmullw => 0xD5,
            SseBinary::Pand => 0xDB,
            SseBinary::Por => 0xEB,
            SseBinary::Pxor => 0xEF,
            SseBinary::Psadbw => 0xF6,
            SseBinary::Punpckl(Lanes::I8x16) => 0x60,
            SseBinary::Punpckl(Lanes::I16x8) => 0x61,
            SseBinary::Punpckl(Lanes::I32x4) => 0x62,
            SseBinary::Punpckl(Lanes::I64x2) => 0x6C,
            SseBinary::Pmaddwd => 0xF5,
            SseBinary::Punpckh(Lanes::I8x16) => 0x68,
            SseBinary::Punpckh(Lanes::I16x8) => 0x69,
            SseBinary::Punpckh(Lanes::I32x4) => 0x6A,
            SseBinary::Punpckh(Lanes::I64x2) => 0x6D,
            SseBinary::Shufps(_) => 0xC6,
            SseBinary::Pack(Lanes::I16x8) => 0x67,
            SseBinary::Pack(Lanes::I32x4) => 0x6B,
            SseBinary::Pack(Lanes::I8x16 | Lanes::I64x2) => {
                unreachable!("SSE2 packs lanes of 16 and 32 bits")
            }
            SseBinary::Pmuludq => 0xF4,
            SseBinary::Pandn => 0xDF,
            SseBinary::Float(op, _) => float_opcode(op),
            SseBinary::FloatCmp(..) => 0xC2,
            SseBinary::Pcmpeq(Lanes::I8x16) => 0x74,
            SseBinary::Pcmpeq(Lanes::I16x8) => 0x75,
            SseBinary::Pcmpeq(Lanes::I32x4) => 0x76,
            SseBinary::Pcmpgt(Lanes::I8x16) => 0x64,
            SseBinary::Pcmpgt(Lanes::I16x8) => 0x65,
            SseBinary::Pcmpgt(Lanes::I32x4) => 0x66,
            SseBinary::Pcmpeq(Lanes::I64x2) | SseBinary::Pcmpgt(Lanes::I64x2) => {
                unreachable!("SSE2 compares lanes of up to 32 bits")
            }
        }
    }
}

fn extreme_opcode(which: IntExtreme, lanes: Lanes) -> u8 {
    match (lanes, which.is_signed, which.is_max) {
        (Lanes::I8x16, false, false) => 0xDA,
        (Lanes::I8x16, false, true) => 0xDE,
        (Lanes::I16x8, true, false) => 0xEA,
        (Lanes::I16x8, true, true) => 0xEE,
        (Lanes::I8x16, true, false) => 0x38,
        (Lanes::I32x4, true, false) => 0x39,
        (Lanes::I16x8, false, false) => 0x3A,
        (Lanes::I32x4, false, false) => 0x3B,
        (Lanes::I8x16, true, true) => 0x3C,
        (Lanes::I32x4, true, true) => 0x3D,
        (Lanes::I16x8, false, true) => 0x3E,
        (Lanes::I32x4, false, true) => 0x3F,
        (Lanes::I64x2, ..) => unreachable!("no minimum of lanes of 64 bits before AVX-512"),
    }
}

/// Which way an SSE2 lane shift by an immediate goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseShift {
    Left,
    RightLogical,
    RightArith,
}

impl SseShift {
    /// The ModRM reg field that selects the shift in `66 0F 71/72/73 /n ib`.
    pub fn modrm_ext(self) -> u8 {
        match self {
            SseShift::Left => 6,
            SseShift::RightLogical => 2,
            SseShift::RightArith => 4,
        }
    }
}

/// The `.rodata` symbol holding a 16-byte vector constant. Named by its value,
/// so every function that needs one constant shares one entry.
pub fn vconst_symbol(bits: u128) -> String {
    format!(".Lv128.{bits:032x}")
}

/// Operand size for width-dependent x86-64 instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpSize {
    S8,
    S16,
    S32,
    S64,
}

impl OpSize {
    pub fn from_int_type(ty: &Type) -> Self {
        match ty {
            Type::I8 => OpSize::S8,
            Type::I16 => OpSize::S16,
            Type::I32 => OpSize::S32,
            Type::I64 => OpSize::S64,
            _ => panic!("OpSize::from_int_type: not an integer type: {ty:?}"),
        }
    }

    pub fn byte_width(self) -> u32 {
        match self {
            OpSize::S8 => 1,
            OpSize::S16 => 2,
            OpSize::S32 => 4,
            OpSize::S64 => 8,
        }
    }
}

/// An integer operation that can update memory in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AluOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

impl AluOp {
    pub fn is_commutative(self) -> bool {
        self != AluOp::Sub
    }
}

/// The opcode byte after `0F` of a float operation, the same for a scalar and for lanes.
pub fn float_opcode(op: FloatOp) -> u8 {
    match op {
        FloatOp::Add => 0x58,
        FloatOp::Mul => 0x59,
        FloatOp::Sub => 0x5C,
        FloatOp::Min => 0x5D,
        FloatOp::Div => 0x5E,
        FloatOp::Max => 0x5F,
    }
}

/// A physical register or virtual register operand.
///
/// Before register allocation operands may be `VReg`. After allocation they
/// must all be `Reg` before encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand {
    Reg(Reg),
    VReg(VReg),
}

/// x86-64 machine instruction.
///
/// Operands are physical registers (`Operand::Reg`) after register allocation.
/// The encoder panics if it encounters a `VReg` operand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachInst {
    // ── Data movement ─────────────────────────────────────────────────────────
    MovRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    MovRI {
        size: OpSize,
        dst: Operand,
        imm: i64,
    },
    /// Load: `dst = [addr]`
    MovRM {
        size: OpSize,
        dst: Operand,
        addr: Addr,
    },
    /// Store: `[addr] = src`
    MovMR {
        size: OpSize,
        addr: Addr,
        src: Operand,
    },
    /// Store of an immediate: `[addr] = imm`
    MovMI {
        size: OpSize,
        addr: Addr,
        imm: i32,
    },

    // ── ALU reg-reg ───────────────────────────────────────────────────────────
    AddRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    AddRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },
    SubRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    SubRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },
    AndRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    AndRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },
    OrRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    OrRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },
    XorRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    XorRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },

    // ── ALU updating memory ───────────────────────────────────────────────────
    /// `[addr] = [addr] op src`
    AluMR {
        op: AluOp,
        size: OpSize,
        addr: Addr,
        src: Operand,
    },
    /// `[addr] = [addr] op imm`
    AluMI {
        op: AluOp,
        size: OpSize,
        addr: Addr,
        imm: i32,
    },

    // ── Volatile and atomic accesses ──────────────────────────────────────────
    /// A load or store that has to happen as written. What rewrites machine code
    /// looks for instructions by name and does not find the one inside.
    Volatile(Box<MachInst>),
    /// Code from outside the compiler, which nothing here looks into.
    Asm(Arc<MachineCode>),
    /// `xchg [addr], reg`, which locks the bus without a prefix.
    Xchg {
        size: OpSize,
        addr: Addr,
        reg: Operand,
    },
    /// `lock xadd [addr], reg`: adds `reg` and leaves the old value there.
    LockXadd {
        size: OpSize,
        addr: Addr,
        reg: Operand,
    },
    /// `lock op [addr], src`.
    LockAluMR {
        op: AluOp,
        size: OpSize,
        addr: Addr,
        src: Operand,
    },
    /// Changes memory by `src` and leaves the old value in RAX, which holds what memory may
    /// hold to begin with. No single instruction does both for a bit operation, so this is a
    /// loop, in which the new value is in the scratch register:
    ///
    /// ```asm
    /// again: mov r11, rax
    ///        op  r11, src
    ///        lock cmpxchg [addr], r11
    ///        jne again
    /// ```
    LockFetchLoop {
        op: AluOp,
        size: OpSize,
        addr: Addr,
        src: Operand,
    },
    /// `lock cmpxchg [addr], src`: writes `src` if memory equals RAX. RAX holds
    /// the old value afterwards either way.
    LockCmpxchg {
        size: OpSize,
        addr: Addr,
        src: Operand,
    },
    Mfence,
    /// Clears the direction flag, so that string instructions go up.
    Cld,
    /// Returns from an interrupt: pops RIP, CS, RFLAGS, RSP and SS.
    Iretq,

    // ── Shifts ────────────────────────────────────────────────────────────────
    ShlRI {
        size: OpSize,
        dst: Operand,
        imm: u8,
    },
    ShrRI {
        size: OpSize,
        dst: Operand,
        imm: u8,
    },
    SarRI {
        size: OpSize,
        dst: Operand,
        imm: u8,
    },
    /// Rotate left by immediate count
    RolRI {
        size: OpSize,
        dst: Operand,
        imm: u8,
    },
    /// Double shift left by immediate count: `dst` shifts left by `imm` and the
    /// vacated low bits come from the high end of `src`, which is not written.
    ShldRRI {
        size: OpSize,
        dst: Operand,
        src: Operand,
        imm: u8,
    },
    /// Set bit `src` of `dst` -- `bts dst, src`. The bit index is taken modulo
    /// the operand size; the previous value of the bit lands in CF.
    BtsRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    /// Clear bit `src` of `dst` -- `btr dst, src`.
    BtrRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    /// Complement bit `src` of `dst` -- `btc dst, src`.
    BtcRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    /// Set bit `imm` of `dst` -- `bts dst, imm8`.
    BtsRI {
        size: OpSize,
        dst: Operand,
        imm: u8,
    },
    /// Clear bit `imm` of `dst` -- `btr dst, imm8`.
    BtrRI {
        size: OpSize,
        dst: Operand,
        imm: u8,
    },
    /// Complement bit `imm` of `dst` -- `btc dst, imm8`.
    BtcRI {
        size: OpSize,
        dst: Operand,
        imm: u8,
    },
    /// Shift left by CL
    ShlRCL {
        size: OpSize,
        dst: Operand,
    },
    /// Rotate left by CL
    RolRCL {
        size: OpSize,
        dst: Operand,
    },
    /// Reverses the order of the bytes of `dst`. Writes no flags.
    Bswap {
        size: OpSize,
        dst: Operand,
    },
    /// Add with the carry flag
    AdcRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    AdcRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },
    /// Subtract, and the carry flag with it
    SbbRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    SbbRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },
    /// Shift right (logical) by CL
    ShrRCL {
        size: OpSize,
        dst: Operand,
    },
    /// Shift right (arithmetic) by CL
    SarRCL {
        size: OpSize,
        dst: Operand,
    },

    // ── Multiply ──────────────────────────────────────────────────────────────
    Imul2RR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    Imul3RRI {
        size: OpSize,
        dst: Operand,
        src: Operand,
        imm: i32,
    },

    // ── LEA ───────────────────────────────────────────────────────────────────
    Lea {
        size: OpSize,
        dst: Operand,
        addr: Addr,
    },

    // ── Compare / Test ────────────────────────────────────────────────────────
    CmpRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    CmpRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },
    TestRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    TestRI {
        size: OpSize,
        dst: Operand,
        imm: i32,
    },

    // ── Stack ─────────────────────────────────────────────────────────────────
    Push {
        src: Operand,
    },
    /// Pushes the eight bytes at `addr`.
    PushM {
        addr: Addr,
    },
    Pop {
        dst: Operand,
    },

    // ── Control flow ──────────────────────────────────────────────────────────
    /// `reads` is every argument register this call passes a value in, and
    /// `RAX` for a variadic callee's vector count in `AL`: the signature is
    /// known where the call is lowered and nowhere after, so it rides here.
    ///
    /// Where `thread_local`, the target is a variable, and the call is the sequence that
    /// returns the address of the running thread's copy.
    CallDirect {
        target: Symbol,
        thread_local: bool,
        conv: CallConv,
        reads: Vec<Reg>,
    },
    /// `reads` as for [`MachInst::CallDirect`].
    CallIndirect {
        target: Operand,
        conv: CallConv,
        reads: Vec<Reg>,
    },
    Ret,
    Jmp {
        target: LabelId,
    },
    /// A tail call: this function's epilogue, then a jump to `target`.
    ///
    /// One instruction rather than an epilogue marker plus a jump, because the
    /// epilogue is encoded from the frame layout at encode time and nothing before
    /// then can spell it. It is a terminator: control does not come back, and the
    /// callee's `ret` returns to *this* function's caller, because the teardown
    /// leaves RSP on the return address and no `call` pushed another.
    TailCallDirect {
        target: String,
        /// The argument registers, as for [`MachInst::CallDirect`].
        reads: Vec<Reg>,
    },
    /// [`MachInst::TailCallDirect`], to the address `target` holds. The epilogue restores the
    /// callee-saved registers before the jump, so `target` is none of them.
    TailCallIndirect {
        target: Operand,
        reads: Vec<Reg>,
    },
    Jcc {
        cc: CondCode,
        target: LabelId,
    },
    /// Jump to the address in entry `index` of a table: `jmp [base + index*8]`.
    ///
    /// `base` holds the address of the table, whose entries are the addresses of `targets` in
    /// order. [`Self::jump_table`] names it.
    TableJmp {
        table: u32,
        base: Operand,
        index: Operand,
        targets: Vec<LabelId>,
    },

    // ── Conditional ───────────────────────────────────────────────────────────
    Setcc {
        cc: CondCode,
        dst: Operand,
    },
    /// `sbb dst, dst` — leaves `-CF` in `dst`: all ones when the carry flag is
    /// set, zero when it is clear. The previous contents of `dst` cancel, so
    /// this reads the flags and nothing else.
    SbbSelf {
        size: OpSize,
        dst: Operand,
    },
    Cmov {
        size: OpSize,
        cc: CondCode,
        dst: Operand,
        src: Operand,
    },

    // ── Division support ──────────────────────────────────────────────────────
    /// Sign-extend EAX into EDX:EAX (32-bit)
    Cdq,
    /// Sign-extend RAX into RDX:RAX (64-bit)
    Cqo,
    /// CWD: sign-extend AX into DX:AX (16-bit)
    Cwd,
    Idiv {
        size: OpSize,
        src: Operand,
    },
    Div {
        size: OpSize,
        src: Operand,
    },
    /// `mul` or `imul` of RAX by a 64-bit register, into RDX:RAX.
    MulWide {
        signed: bool,
        src: Operand,
    },

    // ── Unary ─────────────────────────────────────────────────────────────────
    Neg {
        size: OpSize,
        dst: Operand,
    },
    Not {
        size: OpSize,
        dst: Operand,
    },
    Inc {
        size: OpSize,
        dst: Operand,
    },
    Dec {
        size: OpSize,
        dst: Operand,
    },

    /// `tzcnt dst, src` for the low end and `bsr dst, src` for the high one. A processor
    /// without BMI1 runs the first as `bsf`, which gives the same where a bit is set.
    BitScan {
        end: BitEnd,
        size: OpSize,
        dst: Operand,
        src: Operand,
    },

    /// `op dst, src` or `op dst, src, second`, as [`BitInst::arity`] says.
    Bits {
        op: BitInst,
        size: OpSize,
        dst: Operand,
        src: Operand,
        second: Option<Operand>,
    },
    /// `rorx dst, src, imm`, which writes no flags. It needs BMI2.
    Rorx {
        size: OpSize,
        dst: Operand,
        src: Operand,
        imm: u8,
    },

    // ── NOP ───────────────────────────────────────────────────────────────────
    Nop {
        size: u8,
    },

    // ── Zero/Sign extend ─────────────────────────────────────────────────────
    /// Zero-extend byte to 64-bit
    MovzxBR {
        dst: Operand,
        src: Operand,
    },
    /// Sign-extend byte to 64-bit
    MovsxBR {
        dst: Operand,
        src: Operand,
    },
    /// Zero-extend word to 64-bit
    MovzxWR {
        dst: Operand,
        src: Operand,
    },
    /// Zero-extend byte from memory to 64-bit register: `MOVZX r64, byte ptr [addr]`
    MovzxBRM {
        dst: Operand,
        addr: Addr,
    },
    /// Zero-extend word from memory to 64-bit register: `MOVZX r64, word ptr [addr]`
    MovzxWRM {
        dst: Operand,
        addr: Addr,
    },
    /// Sign-extend byte from memory to 64-bit register: `MOVSX r64, byte ptr [addr]`
    MovsxBRM {
        dst: Operand,
        addr: Addr,
    },
    /// Sign-extend word from memory to 64-bit register: `MOVSX r64, word ptr [addr]`
    MovsxWRM {
        dst: Operand,
        addr: Addr,
    },
    /// Sign-extend word to 64-bit
    MovsxWR {
        dst: Operand,
        src: Operand,
    },
    /// Sign-extend dword to qword (MOVSXD)
    MovsxDR {
        dst: Operand,
        src: Operand,
    },

    // ── SSE FP ────────────────────────────────────────────────────────────────
    MovsdRR {
        dst: Operand,
        src: Operand,
    },
    MovsdRM {
        dst: Operand,
        addr: Addr,
    },
    MovsdMR {
        addr: Addr,
        src: Operand,
    },
    /// `movaps` between registers -- the whole XMM register, whatever its
    /// lanes hold. The copy every XMM register move is emitted as: it writes all
    /// 128 bits, so it carries no dependence on the destination's old value as
    /// `movsd` and `movss` between registers do, and the renamer eliminates it.
    MovapsRR {
        dst: Operand,
        src: Operand,
    },
    /// `pxor` -- the bitwise exclusive or of two XMM registers into `dst`.
    PxorRR {
        dst: Operand,
        src: Operand,
    },
    /// A two-register SSE2 integer instruction (`SseBinary`).
    SseRR {
        op: SseBinary,
        dst: Operand,
        src: Operand,
    },
    /// `psll`/`psrl`/`psra` by an immediate, in place. `lanes` is not `I8x16`,
    /// and not `I64x2` for an arithmetic shift: SSE2 has neither.
    SseShiftI {
        op: SseShift,
        lanes: Lanes,
        dst: Operand,
        imm: u8,
    },
    /// `pshufd dst, src, imm`.
    Pshufd {
        dst: Operand,
        src: Operand,
        imm: u8,
    },
    /// `cvtdq2ps`, or `cvtdq2pd` of the low two lanes.
    IntsToFloats {
        dst: Operand,
        src: Operand,
        to: FloatLanes,
    },
    /// `movd xmm, r32`: the low 32 bits into lane 0, the rest zeroed.
    MovdToXmm {
        dst: Operand,
        src: Operand,
    },
    /// `movd r32, xmm`: lane 0's low 32 bits.
    MovdFromXmm {
        dst: Operand,
        src: Operand,
    },
    /// `movdqu xmm, [rip + vconst_symbol(bits)]`.
    MovdquConst {
        dst: Operand,
        bits: u128,
    },
    /// `op dst, a, b` on 32-byte vectors, each half as [`MachInst::SseRR`] does it.
    YmmRR {
        op: SseBinary,
        dst: Operand,
        a: Operand,
        b: Operand,
    },
    /// [`MachInst::SseShiftI`] on 32-byte vectors.
    YmmShiftI {
        op: SseShift,
        lanes: Lanes,
        dst: Operand,
        src: Operand,
        imm: u8,
    },
    /// [`MachInst::Pshufd`] of each half.
    YmmPshufd {
        dst: Operand,
        src: Operand,
        imm: u8,
    },
    /// `vcvtdq2ps ymm, ymm`.
    YmmIntsToFloats {
        dst: Operand,
        src: Operand,
    },
    YmmLoad {
        dst: Operand,
        addr: Addr,
    },
    YmmStore {
        addr: Addr,
        src: Operand,
    },
    /// The lower half: `vmovdqa xmm, xmm`.
    YmmLow {
        dst: Operand,
        src: Operand,
    },
    /// The upper half: `vextracti128 xmm, ymm, 1`.
    YmmHigh {
        dst: Operand,
        src: Operand,
    },
    /// A vector of two halves: `vinserti128 ymm, low, high, 1`.
    YmmJoin {
        dst: Operand,
        low: Operand,
        high: Operand,
    },
    /// Lane 0 of `src` in every lane: `vpbroadcast{b,w,d,q} ymm, xmm`.
    YmmBroadcast {
        lanes: Lanes,
        dst: Operand,
        src: Operand,
    },
    /// `vbroadcasti128 ymm, [rip + vconst_symbol(bits)]`.
    YmmTwiceConst {
        dst: Operand,
        bits: u128,
    },
    /// `vzeroupper`. The upper halves cost every older-encoded instruction after them a wait.
    ZeroUpper,
    /// `movdqu` -- a whole XMM register to or from memory or another register.
    MovdquRR {
        dst: Operand,
        src: Operand,
    },
    MovdquRM {
        dst: Operand,
        addr: Addr,
    },
    MovdquMR {
        addr: Addr,
        src: Operand,
    },
    MovssRR {
        dst: Operand,
        src: Operand,
    },
    MovssRM {
        dst: Operand,
        addr: Addr,
    },
    MovssMR {
        addr: Addr,
        src: Operand,
    },

    // ── FP arithmetic (double) ────────────────────────────────────────────────
    AddsdRR {
        dst: Operand,
        src: Operand,
    },
    SubsdRR {
        dst: Operand,
        src: Operand,
    },
    MulsdRR {
        dst: Operand,
        src: Operand,
    },
    DivsdRR {
        dst: Operand,
        src: Operand,
    },
    SqrtsdRR {
        dst: Operand,
        src: Operand,
    },

    // ── FP arithmetic (single) ────────────────────────────────────────────────
    AddssRR {
        dst: Operand,
        src: Operand,
    },
    SubssRR {
        dst: Operand,
        src: Operand,
    },
    MulssRR {
        dst: Operand,
        src: Operand,
    },
    DivssRR {
        dst: Operand,
        src: Operand,
    },
    SqrtssRR {
        dst: Operand,
        src: Operand,
    },

    /// `dst = dst op [addr]`, on an `f64` when `double` and an `f32` otherwise.
    FloatRM {
        op: FloatOp,
        double: bool,
        dst: Operand,
        addr: Addr,
    },

    // ── FP comparison ─────────────────────────────────────────────────────────
    UcomisdRR {
        src1: Operand,
        src2: Operand,
    },
    UcomissRR {
        src1: Operand,
        src2: Operand,
    },

    // ── SSE FP conversion ──────────────────────────────────────────────────────
    /// cvtsi2sd: GPR -> XMM (int -> f64).
    /// `size` is the *source* width: `S32` for `cvtsi2sd xmm, r32`, `S64` for
    /// the REX.W form. Using S64 on a 32-bit value converts undefined high bits.
    Cvtsi2sdRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    /// cvtsi2ss: GPR -> XMM (int -> f32). `size` is the source width.
    Cvtsi2ssRR {
        size: OpSize,
        dst: Operand,
        src: Operand,
    },
    /// cvttsd2si: XMM -> GPR (f64 -> int, truncation)
    Cvttsd2siRR {
        dst: Operand,
        src: Operand,
    },
    /// cvttss2si: XMM -> GPR (f32 -> int, truncation)
    Cvttss2siRR {
        dst: Operand,
        src: Operand,
    },
    /// cvtsd2ss: XMM -> XMM (f64 -> f32)
    Cvtsd2ssRR {
        dst: Operand,
        src: Operand,
    },
    /// cvtss2sd: XMM -> XMM (f32 -> f64)
    Cvtss2sdRR {
        dst: Operand,
        src: Operand,
    },

    // ── Bitcast / MOVQ between GPR and XMM ───────────────────────────────────
    /// MOVQ xmm, r/m64  (66 REX.W 0F 6E /r) — move 64-bit integer into XMM.
    MovqToXmm {
        dst: Operand, // XMM
        src: Operand, // GPR
    },
    /// MOVQ r/m64, xmm  (66 REX.W 0F 7E /r) — move XMM bits into 64-bit integer register.
    MovqFromXmm {
        dst: Operand, // GPR
        src: Operand, // XMM
    },

    // ── RIP-relative LEA ─────────────────────────────────────────────────────
    /// LEA dst, [RIP + symbol] — load effective address of a global symbol.
    LeaRipRelative {
        dst: Operand,
        symbol: String,
    },
    /// MOV dst, [RIP + symbol@GOTPCREL] — load the address of a global symbol from the global
    /// offset table.
    LoadGotEntry {
        dst: Operand,
        symbol: String,
    },

    // ── Thread-local variables ───────────────────────────────────────────────
    /// MOV dst, FS:[0] -- the thread pointer, which is stored where it points to.
    LoadThreadPointer {
        dst: Operand,
    },
    /// LEA dst, [dst + symbol@tpoff] -- from the thread pointer to a variable.
    LeaThreadLocal {
        dst: Operand,
        symbol: String,
    },
    /// MOV dst, [RIP + symbol@gottpoff] -- a variable's distance from the thread pointer.
    LoadThreadOffset {
        dst: Operand,
        symbol: String,
    },
}

// ── Register effects ─────────────────────────────────────────────────────────

/// Physical registers an instruction reads and writes.
///
/// Used by the machine-level verifier (`crate::verify`) to check that nothing
/// reads a register before something writes it. Every bug it exists to catch
/// -- a folded addressing mode using the wrong index, a load reading a stale
/// register after its value was spilled, an address computation emitted after
/// the store that uses it -- shows up as exactly that.
///
/// Conventions:
/// - x86 two-operand ALU forms read *and* write `dst`, so it appears in both.
/// - `cmp`/`test`/`ucomis*` only write flags, so `dst` is a use and nothing is
///   defined.
/// - `mov`-like forms overwrite `dst`, so it is a def only.
/// - A memory operand contributes its base and index registers as uses.
/// - Calls are treated as defining every caller-saved register: after a call
///   those registers hold something, so reading one is not a use-before-def
///   even though the value is the callee's.
impl MachInst {
    /// The memory operand this instruction reads from, if any.
    ///
    /// `Lea` is excluded deliberately: it computes an address and reads no
    /// memory, so a `lea` naming a spill slot is not a reload of it.
    pub fn mem_load_addr(&self) -> Option<&Addr> {
        match self {
            MachInst::MovRM { addr, .. }
            | MachInst::AluMR { addr, .. }
            | MachInst::AluMI { addr, .. }
            | MachInst::MovzxBRM { addr, .. }
            | MachInst::MovzxWRM { addr, .. }
            | MachInst::MovsxBRM { addr, .. }
            | MachInst::MovsxWRM { addr, .. }
            | MachInst::MovsdRM { addr, .. }
            | MachInst::FloatRM { addr, .. }
            | MachInst::MovdquRM { addr, .. }
            | MachInst::YmmLoad { addr, .. }
            | MachInst::Xchg { addr, .. }
            | MachInst::LockXadd { addr, .. }
            | MachInst::LockAluMR { addr, .. }
            | MachInst::LockFetchLoop { addr, .. }
            | MachInst::LockCmpxchg { addr, .. }
            | MachInst::MovssRM { addr, .. } => Some(addr),
            MachInst::Volatile(inst) => inst.mem_load_addr(),
            _ => None,
        }
    }

    /// The memory operand this instruction writes to, if any.
    pub fn mem_store_addr(&self) -> Option<&Addr> {
        match self {
            MachInst::MovMR { addr, .. }
            | MachInst::MovMI { addr, .. }
            | MachInst::AluMR { addr, .. }
            | MachInst::AluMI { addr, .. }
            | MachInst::MovsdMR { addr, .. }
            | MachInst::MovdquMR { addr, .. }
            | MachInst::YmmStore { addr, .. }
            | MachInst::Xchg { addr, .. }
            | MachInst::LockXadd { addr, .. }
            | MachInst::LockAluMR { addr, .. }
            | MachInst::LockFetchLoop { addr, .. }
            | MachInst::LockCmpxchg { addr, .. }
            | MachInst::MovssMR { addr, .. } => Some(addr),
            MachInst::Volatile(inst) => inst.mem_store_addr(),
            _ => None,
        }
    }

    /// The address in this instruction, whether it reads there, writes there or only computes it.
    pub fn addr_mut(&mut self) -> Option<&mut Addr> {
        match self {
            MachInst::MovRM { addr, .. }
            | MachInst::MovMR { addr, .. }
            | MachInst::MovMI { addr, .. }
            | MachInst::AluMR { addr, .. }
            | MachInst::AluMI { addr, .. }
            | MachInst::Lea { addr, .. }
            | MachInst::MovzxBRM { addr, .. }
            | MachInst::MovzxWRM { addr, .. }
            | MachInst::MovsxBRM { addr, .. }
            | MachInst::MovsxWRM { addr, .. }
            | MachInst::MovsdRM { addr, .. }
            | MachInst::MovsdMR { addr, .. }
            | MachInst::MovssRM { addr, .. }
            | MachInst::MovssMR { addr, .. }
            | MachInst::FloatRM { addr, .. }
            | MachInst::MovdquRM { addr, .. }
            | MachInst::MovdquMR { addr, .. }
            | MachInst::YmmLoad { addr, .. }
            | MachInst::YmmStore { addr, .. }
            | MachInst::Xchg { addr, .. }
            | MachInst::LockXadd { addr, .. }
            | MachInst::LockAluMR { addr, .. }
            | MachInst::LockFetchLoop { addr, .. }
            | MachInst::LockCmpxchg { addr, .. } => Some(addr),
            MachInst::Volatile(inst) => inst.addr_mut(),
            _ => None,
        }
    }

    /// Whether this instruction reads EFLAGS, a jump on a condition included.
    pub fn reads_flags(&self) -> bool {
        matches!(
            self,
            MachInst::Jcc { .. }
                | MachInst::Cmov { .. }
                | MachInst::Setcc { .. }
                | MachInst::SbbSelf { .. }
                | MachInst::AdcRR { .. }
                | MachInst::AdcRI { .. }
                | MachInst::SbbRR { .. }
                | MachInst::SbbRI { .. }
        )
    }

    /// The operands this instruction reads and does not write, where any general register of
    /// the same width does as well. A register an address reads is in [`Self::addr_mut`].
    pub fn sources_mut(&mut self) -> Vec<&mut Operand> {
        match self {
            MachInst::CmpRR { dst, src, .. } | MachInst::TestRR { dst, src, .. } => vec![dst, src],
            MachInst::CmpRI { dst, .. } | MachInst::TestRI { dst, .. } => vec![dst],
            MachInst::MovRR { src, .. }
            | MachInst::MovzxBR { src, .. }
            | MachInst::MovzxWR { src, .. }
            | MachInst::MovsxBR { src, .. }
            | MachInst::MovsxWR { src, .. }
            | MachInst::MovsxDR { src, .. }
            | MachInst::AddRR { src, .. }
            | MachInst::SubRR { src, .. }
            | MachInst::AndRR { src, .. }
            | MachInst::OrRR { src, .. }
            | MachInst::XorRR { src, .. }
            | MachInst::AdcRR { src, .. }
            | MachInst::SbbRR { src, .. }
            | MachInst::Imul2RR { src, .. }
            | MachInst::Imul3RRI { src, .. }
            | MachInst::BitScan { src, .. }
            | MachInst::Cmov { src, .. }
            | MachInst::MovMR { src, .. }
            | MachInst::AluMR { src, .. }
            | MachInst::MovdToXmm { src, .. }
            | MachInst::MovqToXmm { src, .. }
            | MachInst::Cvtsi2sdRR { src, .. }
            | MachInst::Rorx { src, .. }
            | MachInst::Cvtsi2ssRR { src, .. } => vec![src],
            MachInst::Bits { src, second, .. } => iter::once(src).chain(second).collect(),
            _ => Vec::new(),
        }
    }

    /// How many bytes this instruction moves RSP down by, or `None` when it writes
    /// RSP in a way that does not say. A call is none, since RSP is back once it
    /// returns.
    pub fn stack_growth(&self) -> Option<i32> {
        match self {
            MachInst::Push { .. } | MachInst::PushM { .. } => Some(8),
            MachInst::Pop { .. } => Some(-8),
            MachInst::SubRI {
                dst: Operand::Reg(Reg::RSP),
                imm,
                ..
            } => Some(*imm),
            MachInst::AddRI {
                dst: Operand::Reg(Reg::RSP),
                imm,
                ..
            } => Some(-*imm),
            other if other.defs().contains(&Reg::RSP) => None,
            _ => Some(0),
        }
    }

    /// Registers this instruction writes.
    pub fn defs(&self) -> Vec<Reg> {
        match self {
            MachInst::AddRR { dst, .. } => collect(&[dst]),
            MachInst::SubRR { dst, .. } => collect(&[dst]),
            MachInst::AndRR { dst, .. } => collect(&[dst]),
            MachInst::OrRR { dst, .. } => collect(&[dst]),
            MachInst::XorRR { dst, .. } => collect(&[dst]),
            MachInst::Imul2RR { dst, .. } => collect(&[dst]),
            MachInst::AddsdRR { dst, .. } => collect(&[dst]),
            MachInst::SubsdRR { dst, .. } => collect(&[dst]),
            MachInst::MulsdRR { dst, .. } => collect(&[dst]),
            MachInst::DivsdRR { dst, .. } => collect(&[dst]),
            MachInst::AddssRR { dst, .. } => collect(&[dst]),
            MachInst::SubssRR { dst, .. } => collect(&[dst]),
            MachInst::MulssRR { dst, .. } => collect(&[dst]),
            MachInst::DivssRR { dst, .. } => collect(&[dst]),
            MachInst::MovRR { dst, .. } => collect(&[dst]),
            MachInst::MovzxBR { dst, .. } => collect(&[dst]),
            MachInst::MovsxBR { dst, .. } => collect(&[dst]),
            MachInst::MovzxWR { dst, .. } => collect(&[dst]),
            MachInst::MovsxWR { dst, .. } => collect(&[dst]),
            MachInst::MovsxDR { dst, .. } => collect(&[dst]),
            MachInst::MovsdRR { dst, .. } => collect(&[dst]),
            MachInst::MovdquRR { dst, .. } => collect(&[dst]),
            MachInst::MovapsRR { dst, .. } => collect(&[dst]),
            MachInst::PxorRR { dst, .. } => collect(&[dst]),
            MachInst::YmmRR { dst, .. }
            | MachInst::YmmShiftI { dst, .. }
            | MachInst::YmmPshufd { dst, .. }
            | MachInst::YmmIntsToFloats { dst, .. }
            | MachInst::YmmLoad { dst, .. }
            | MachInst::YmmLow { dst, .. }
            | MachInst::YmmHigh { dst, .. }
            | MachInst::YmmBroadcast { dst, .. }
            | MachInst::YmmJoin { dst, .. }
            | MachInst::YmmTwiceConst { dst, .. } => collect(&[dst]),
            // The lower halves stay, and nothing reads an upper one after it.
            MachInst::YmmStore { .. } | MachInst::ZeroUpper => Vec::new(),
            MachInst::SseRR { dst, .. }
            | MachInst::SseShiftI { dst, .. }
            | MachInst::Pshufd { dst, .. }
            | MachInst::IntsToFloats { dst, .. }
            | MachInst::MovdToXmm { dst, .. }
            | MachInst::MovdFromXmm { dst, .. }
            | MachInst::MovdquConst { dst, .. } => collect(&[dst]),
            MachInst::MovssRR { dst, .. } => collect(&[dst]),
            MachInst::SqrtsdRR { dst, .. } => collect(&[dst]),
            MachInst::SqrtssRR { dst, .. } => collect(&[dst]),
            MachInst::Cvttsd2siRR { dst, .. } => collect(&[dst]),
            MachInst::Cvttss2siRR { dst, .. } => collect(&[dst]),
            MachInst::Cvtsd2ssRR { dst, .. } => collect(&[dst]),
            MachInst::Cvtss2sdRR { dst, .. } => collect(&[dst]),
            MachInst::MovqToXmm { dst, .. } => collect(&[dst]),
            MachInst::MovqFromXmm { dst, .. } => collect(&[dst]),
            MachInst::Cvtsi2sdRR { dst, .. } => collect(&[dst]),
            MachInst::Cvtsi2ssRR { dst, .. } => collect(&[dst]),
            MachInst::Imul3RRI { dst, .. } => collect(&[dst]),
            MachInst::BitScan { dst, .. }
            | MachInst::Bits { dst, .. }
            | MachInst::Rorx { dst, .. } => collect(&[dst]),
            MachInst::Cmov { dst, .. } => collect(&[dst]),
            MachInst::CmpRR { .. } => Vec::new(),
            MachInst::TestRR { .. } => Vec::new(),
            MachInst::CmpRI { .. } => Vec::new(),
            MachInst::TestRI { .. } => Vec::new(),
            MachInst::UcomisdRR { src1: _, src2: _ } => Vec::new(),
            MachInst::UcomissRR { src1: _, src2: _ } => Vec::new(),
            MachInst::AddRI { dst, .. } => collect(&[dst]),
            MachInst::SubRI { dst, .. } => collect(&[dst]),
            MachInst::AndRI { dst, .. } => collect(&[dst]),
            MachInst::OrRI { dst, .. } => collect(&[dst]),
            MachInst::XorRI { dst, .. } => collect(&[dst]),
            MachInst::ShlRI { dst, .. } => collect(&[dst]),
            MachInst::ShrRI { dst, .. } => collect(&[dst]),
            MachInst::SarRI { dst, .. } => collect(&[dst]),
            MachInst::RolRI { dst, .. } => collect(&[dst]),
            MachInst::ShldRRI { dst, .. } => collect(&[dst]),
            MachInst::BtsRR { dst, .. }
            | MachInst::BtrRR { dst, .. }
            | MachInst::BtcRR { dst, .. }
            | MachInst::BtsRI { dst, .. }
            | MachInst::BtrRI { dst, .. }
            | MachInst::BtcRI { dst, .. } => collect(&[dst]),
            MachInst::Neg { dst, .. } => collect(&[dst]),
            MachInst::Not { dst, .. } => collect(&[dst]),
            MachInst::Inc { dst, .. } => collect(&[dst]),
            MachInst::Dec { dst, .. } => collect(&[dst]),
            MachInst::ShlRCL { dst, .. } => collect(&[dst]),
            MachInst::ShrRCL { dst, .. }
            | MachInst::RolRCL { dst, .. }
            | MachInst::Bswap { dst, .. }
            | MachInst::AdcRR { dst, .. }
            | MachInst::AdcRI { dst, .. }
            | MachInst::SbbRR { dst, .. }
            | MachInst::SbbRI { dst, .. } => collect(&[dst]),
            MachInst::SarRCL { dst, .. } => collect(&[dst]),
            MachInst::MovRI { dst, .. } => collect(&[dst]),
            MachInst::Setcc { dst, .. } => collect(&[dst]),
            MachInst::SbbSelf { dst, .. } => collect(&[dst]),
            MachInst::MovRM { dst, .. } => collect(&[dst]),
            MachInst::Lea { dst, .. } => collect(&[dst]),
            MachInst::MovzxBRM { dst, .. } => collect(&[dst]),
            MachInst::MovzxWRM { dst, .. } => collect(&[dst]),
            MachInst::MovsxBRM { dst, .. } => collect(&[dst]),
            MachInst::MovsxWRM { dst, .. } => collect(&[dst]),
            MachInst::MovsdRM { dst, .. } => collect(&[dst]),
            MachInst::FloatRM { dst, .. } => collect(&[dst]),
            MachInst::MovdquRM { dst, .. } => collect(&[dst]),
            MachInst::MovssRM { dst, .. } => collect(&[dst]),
            MachInst::AluMR { .. } | MachInst::AluMI { .. } | MachInst::LockAluMR { .. } => {
                Vec::new()
            }
            MachInst::LockFetchLoop { .. } => vec![Reg::RAX, SCRATCH_GPR],
            MachInst::Volatile(inst) => inst.defs(),
            MachInst::Asm(asm) => asm.overwritten().iter().collect(),
            MachInst::Xchg { reg, .. } | MachInst::LockXadd { reg, .. } => collect(&[reg]),
            MachInst::LockCmpxchg { .. } => vec![Reg::RAX],
            MachInst::Mfence | MachInst::Cld | MachInst::Iretq => Vec::new(),
            MachInst::MovMR { .. } => Vec::new(),
            MachInst::MovMI { .. } => Vec::new(),
            MachInst::MovsdMR { .. } => Vec::new(),
            MachInst::MovdquMR { .. } => Vec::new(),
            MachInst::MovssMR { .. } => Vec::new(),
            MachInst::Push { .. } | MachInst::PushM { .. } => Vec::new(),
            MachInst::Pop { dst } => collect(&[dst]),
            MachInst::Idiv { .. } => vec![Reg::RAX, Reg::RDX],
            MachInst::Div { .. } => vec![Reg::RAX, Reg::RDX],
            MachInst::MulWide { .. } => vec![Reg::RAX, Reg::RDX],
            MachInst::LeaRipRelative { dst, .. }
            | MachInst::LoadGotEntry { dst, .. }
            | MachInst::LoadThreadPointer { dst }
            | MachInst::LeaThreadLocal { dst, .. }
            | MachInst::LoadThreadOffset { dst, .. } => collect(&[dst]),
            MachInst::CallDirect { conv, .. } | MachInst::CallIndirect { conv, .. } => {
                conv.caller_saved().iter().collect()
            }
            // cdq/cqo sign-extend RAX into RDX; cbw/cwd widen within RAX.
            MachInst::Cdq | MachInst::Cqo | MachInst::Cwd => vec![Reg::RDX],
            MachInst::Ret
            | MachInst::Jmp { .. }
            | MachInst::TailCallDirect { .. }
            | MachInst::TailCallIndirect { .. }
            | MachInst::Jcc { .. }
            | MachInst::TableJmp { .. }
            | MachInst::Nop { .. } => Vec::new(),
        }
    }

    /// The name of the table that a [`Self::TableJmp`] of the function reads. No C name has
    /// a dot in front.
    pub fn jump_table(function: &str, table: u32) -> String {
        format!(".Lswitch.{function}.{table}")
    }

    /// The labels this can jump to.
    pub fn jump_targets(&self) -> &[LabelId] {
        match self {
            MachInst::Jmp { target } | MachInst::Jcc { target, .. } => std::slice::from_ref(target),
            MachInst::TableJmp { targets, .. } => targets,
            _ => &[],
        }
    }

    pub fn jump_targets_mut(&mut self) -> &mut [LabelId] {
        match self {
            MachInst::Jmp { target } | MachInst::Jcc { target, .. } => std::slice::from_mut(target),
            MachInst::TableJmp { targets, .. } => targets,
            _ => &mut [],
        }
    }

    /// Registers this instruction reads.
    #[expect(
        clippy::too_many_lines,
        reason = "an exhaustive table, one arm per instruction"
    )]
    pub fn uses(&self) -> Vec<Reg> {
        // `xor r, r`, `sub r, r` and `pxor x, x` are zeroing idioms: the
        // result does not depend on the previous contents, and every x86
        // implementation recognizes them as such. Treating them as reads would
        // report a use-before-def on the standard way of materializing zero.
        if let MachInst::XorRR { dst, src, .. }
        | MachInst::SubRR { dst, src, .. }
        | MachInst::PxorRR { dst, src } = self
            && dst == src
        {
            return Vec::new();
        }
        match self {
            MachInst::AddRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::SubRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::AndRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::OrRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::XorRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::Imul2RR { dst, src, .. } => collect(&[dst, src]),
            MachInst::AddsdRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::SubsdRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::MulsdRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::DivsdRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::AddssRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::SubssRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::MulssRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::DivssRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::MovRR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovzxBR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovsxBR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovzxWR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovsxWR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovsxDR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovsdRR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovdquRR { dst: _, src, .. } => collect(&[src]),
            MachInst::MovapsRR { dst: _, src } => collect(&[src]),
            MachInst::PxorRR { dst, src } => collect(&[dst, src]),
            MachInst::YmmRR { a, b, .. } => collect(&[a, b]),
            MachInst::YmmJoin { low, high, .. } => collect(&[low, high]),
            MachInst::YmmShiftI { src, .. }
            | MachInst::YmmPshufd { src, .. }
            | MachInst::YmmIntsToFloats { src, .. }
            | MachInst::YmmLow { src, .. }
            | MachInst::YmmHigh { src, .. }
            | MachInst::YmmBroadcast { src, .. } => collect(&[src]),
            MachInst::YmmLoad { addr, .. } => addr_regs(addr),
            MachInst::YmmStore { addr, src } => {
                let mut regs = addr_regs(addr);
                regs.extend(collect(&[src]));
                regs
            }
            MachInst::YmmTwiceConst { .. } | MachInst::ZeroUpper => Vec::new(),
            MachInst::SseRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::SseShiftI { dst, .. } => collect(&[dst]),
            MachInst::Pshufd { src, .. }
            | MachInst::IntsToFloats { src, .. }
            | MachInst::MovdToXmm { src, .. }
            | MachInst::MovdFromXmm { src, .. } => collect(&[src]),
            MachInst::MovdquConst { .. } => Vec::new(),
            MachInst::MovssRR { dst: _, src, .. } => collect(&[src]),
            MachInst::SqrtsdRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::SqrtssRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::Cvttsd2siRR { dst: _, src, .. } => collect(&[src]),
            MachInst::Cvttss2siRR { dst: _, src, .. } => collect(&[src]),
            MachInst::Cvtsd2ssRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::Cvtss2sdRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::MovqToXmm { dst: _, src, .. } => collect(&[src]),
            MachInst::MovqFromXmm { dst: _, src, .. } => collect(&[src]),
            MachInst::Cvtsi2sdRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::Cvtsi2ssRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::Imul3RRI { dst: _, src, .. } => collect(&[src]),
            MachInst::BitScan { src, .. } | MachInst::Rorx { src, .. } => collect(&[src]),
            MachInst::Bits { src, second, .. } => match second {
                Some(second) => collect(&[src, second]),
                None => collect(&[src]),
            },
            MachInst::Cmov { dst, src, .. } => collect(&[dst, src]),
            MachInst::CmpRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::TestRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::CmpRI { dst, .. } => collect(&[dst]),
            MachInst::TestRI { dst, .. } => collect(&[dst]),
            MachInst::UcomisdRR { src1, src2 } => collect(&[src1, src2]),
            MachInst::UcomissRR { src1, src2 } => collect(&[src1, src2]),
            MachInst::AddRI { dst, .. } => collect(&[dst]),
            MachInst::SubRI { dst, .. } => collect(&[dst]),
            MachInst::AndRI { dst, .. } => collect(&[dst]),
            MachInst::OrRI { dst, .. } => collect(&[dst]),
            MachInst::XorRI { dst, .. } => collect(&[dst]),
            MachInst::ShlRI { dst, .. } => collect(&[dst]),
            MachInst::ShrRI { dst, .. } => collect(&[dst]),
            MachInst::SarRI { dst, .. } => collect(&[dst]),
            MachInst::RolRI { dst, .. } => collect(&[dst]),
            MachInst::ShldRRI { dst, src, .. } => collect(&[dst, src]),
            MachInst::BtsRR { dst, src, .. }
            | MachInst::BtrRR { dst, src, .. }
            | MachInst::BtcRR { dst, src, .. } => collect(&[dst, src]),
            MachInst::BtsRI { dst, .. }
            | MachInst::BtrRI { dst, .. }
            | MachInst::BtcRI { dst, .. } => collect(&[dst]),
            MachInst::Neg { dst, .. } => collect(&[dst]),
            MachInst::Not { dst, .. } => collect(&[dst]),
            MachInst::Inc { dst, .. } => collect(&[dst]),
            MachInst::Dec { dst, .. } => collect(&[dst]),
            MachInst::ShlRCL { dst, .. } => {
                let mut v = collect(&[dst]);
                v.push(Reg::RCX);
                v
            }
            MachInst::Bswap { dst, .. }
            | MachInst::AdcRI { dst, .. }
            | MachInst::SbbRI { dst, .. } => collect(&[dst]),
            MachInst::AdcRR { dst, src, .. } | MachInst::SbbRR { dst, src, .. } => {
                collect(&[dst, src])
            }
            MachInst::ShrRCL { dst, .. } | MachInst::RolRCL { dst, .. } => {
                let mut v = collect(&[dst]);
                v.push(Reg::RCX);
                v
            }
            MachInst::SarRCL { dst, .. } => {
                let mut v = collect(&[dst]);
                v.push(Reg::RCX);
                v
            }
            MachInst::MovRI { .. } => Vec::new(),
            MachInst::Setcc { .. } | MachInst::SbbSelf { .. } => Vec::new(),
            MachInst::MovRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::Lea { dst: _, addr, .. } => addr_regs(addr),
            MachInst::MovzxBRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::MovzxWRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::MovsxBRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::MovsxWRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::MovsdRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::FloatRM { dst, addr, .. } => {
                let mut regs = collect(&[dst]);
                regs.extend(addr_regs(addr));
                regs
            }
            MachInst::MovdquRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::MovssRM { dst: _, addr, .. } => addr_regs(addr),
            MachInst::MovMR { addr, src, .. }
            | MachInst::AluMR { addr, src, .. }
            | MachInst::LockAluMR { addr, src, .. } => {
                let mut v = addr_regs(addr);
                v.extend(collect(&[src]));
                v
            }
            MachInst::MovMI { addr, .. } | MachInst::AluMI { addr, .. } => addr_regs(addr),
            MachInst::Volatile(inst) => inst.uses(),
            MachInst::Asm(asm) => asm.inputs.clone(),
            MachInst::Xchg { addr, reg, .. } | MachInst::LockXadd { addr, reg, .. } => {
                let mut v = addr_regs(addr);
                v.extend(collect(&[reg]));
                v
            }
            MachInst::LockCmpxchg { addr, src, .. } | MachInst::LockFetchLoop { addr, src, .. } => {
                let mut v = addr_regs(addr);
                v.extend(collect(&[src]));
                v.push(Reg::RAX);
                v
            }
            MachInst::Mfence | MachInst::Cld | MachInst::Iretq => Vec::new(),
            MachInst::MovsdMR { addr, src, .. } | MachInst::MovdquMR { addr, src, .. } => {
                let mut v = addr_regs(addr);
                v.extend(collect(&[src]));
                v
            }
            MachInst::MovssMR { addr, src, .. } => {
                let mut v = addr_regs(addr);
                v.extend(collect(&[src]));
                v
            }
            MachInst::Push { src } => collect(&[src]),
            MachInst::PushM { addr } => addr_regs(addr),
            MachInst::Pop { dst: _ } => Vec::new(),
            MachInst::Idiv { src, .. } => {
                let mut v = collect(&[src]);
                v.extend([Reg::RAX, Reg::RDX]);
                v
            }
            MachInst::MulWide { src, .. } => {
                let mut v = collect(&[src]);
                v.push(Reg::RAX);
                v
            }
            MachInst::Div { src, .. } => {
                let mut v = collect(&[src]);
                v.extend([Reg::RAX, Reg::RDX]);
                v
            }
            MachInst::LeaRipRelative { .. }
            | MachInst::LoadGotEntry { .. }
            | MachInst::LoadThreadPointer { .. }
            | MachInst::LoadThreadOffset { .. } => Vec::new(),
            MachInst::LeaThreadLocal { dst, .. } => collect(&[dst]),
            MachInst::CallDirect { reads, .. } | MachInst::TailCallDirect { reads, .. } => {
                reads.clone()
            }
            MachInst::CallIndirect { target, reads, .. }
            | MachInst::TailCallIndirect { target, reads } => {
                let mut v = collect(&[target]);
                v.extend(reads.iter().copied());
                v
            }
            MachInst::TableJmp { base, index, .. } => collect(&[base, index]),
            MachInst::Cdq | MachInst::Cqo | MachInst::Cwd => vec![Reg::RAX],
            MachInst::Ret | MachInst::Jmp { .. } | MachInst::Jcc { .. } | MachInst::Nop { .. } => {
                Vec::new()
            }
        }
    }
}

/// Physical registers in an operand list, skipping any that is still virtual.
fn collect(ops: &[&Operand]) -> Vec<Reg> {
    ops.iter()
        .filter_map(|o| match o {
            Operand::Reg(r) => Some(*r),
            Operand::VReg(_) => None,
        })
        .collect()
}

/// Base and index registers of a memory operand.
fn addr_regs(addr: &Addr) -> Vec<Reg> {
    addr.base.into_iter().chain(addr.index).collect()
}
