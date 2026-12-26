mod classes;
mod typing;

pub use crate::ir::bits::BitInst;
use crate::ir::call_conv::CallConv;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::SyncOp;
use crate::ir::machine_code::AsmOp;
use crate::ir::types::Type;
pub use crate::ir::vector::{SseOp, VecOp};
pub use crate::ir::xor_table::XorTable;
use crate::x86::abi::return_regs;
use crate::x86::reg::{Reg, RegClass};

/// Opaque identifier for an e-class.
/// `ClassId::NONE` is used as a sentinel for absent optional operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClassId(pub u32);

impl ClassId {
    /// Sentinel value meaning "no operand" (e.g. missing index in Addr/X86Lea4).
    pub const NONE: ClassId = ClassId(u32::MAX);
}

/// An end of an integer, for [`PureOp::BitScan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BitEnd {
    Low,
    High,
}

/// An operation on two integers of one type, for [`PureOp::ArithFlags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Arith {
    Add,
    Sub,
    Mul,
}

/// Generic, target-independent IR operations.
///
/// Every one of these **must be lowered by the e-graph's isel phases before
/// extraction**: `cost.rs` prices the whole type at infinity and `lower`
/// rejects it, each with one arm rather than a list of variants that can drift
/// apart. That drift is why this type exists -- the two lists were enumerated
/// separately and had already disagreed about `Fcmp`.
///
/// Arity is fixed per variant and the result type is derivable from
/// `Op::result_type`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PureOp {
    // ── Arithmetic ───────────────────────────────────────────────────────────
    Add,
    Sub,
    Mul,
    UDiv,
    SDiv,
    URem,
    SRem,

    // ── Bitwise ──────────────────────────────────────────────────────────────
    And,
    Or,
    Xor,
    /// Logical shift left
    Shl,
    /// Logical shift right
    Shr,
    /// Arithmetic shift right
    Sar,

    // ── Conversion ───────────────────────────────────────────────────────────
    /// Sign-extend child to target type.
    Sext(Type),
    /// Zero-extend child to target type.
    Zext(Type),
    /// Truncate child to target type.
    Trunc(Type),
    /// Reinterpret bits as target type.
    Bitcast(Type),

    /// The number of the lowest or the highest bit that is set, counted from bit 0, in an
    /// integer of 32 or 64 bits. The result has the operand's type, and is any value when no
    /// bit is set.
    BitScan(BitEnd),
    /// The bytes of an integer of 32 or 64 bits in the opposite order.
    ByteSwap,
    /// The first operand rotated left by the second, which may be of another width and is
    /// taken modulo the first one's.
    Rotl,

    // ── Arithmetic that says more than its result ────────────────────────────
    /// The flags of an operation on two integers, of 32 or 64 bits for a product. Of them,
    /// [`CondCode::Overflow`] says whether the signed result did not fit, and
    /// [`CondCode::Ult`] whether the unsigned one of an addition or a subtraction did not.
    ArithFlags(Arith),
    /// `(flags, a, b)`: `a + b`, and one more if the unsigned addition `flags` are of did not
    /// fit.
    AddCarry,
    /// `(flags, a, b)`: `a - b`, and one less if the unsigned subtraction `flags` are of did
    /// not fit.
    SubBorrow,

    // ── Constants ────────────────────────────────────────────────────────────
    /// Typed integer constant; the `Type` determines the e-class type.
    Iconst(i64, Type),
    /// FP constant stored as raw IEEE 754 bits (use `f64::to_bits()` / `f32::to_bits()`).
    /// The `Type` determines F32 vs F64.
    Fconst(u64, Type),

    // ── Function parameters ───────────────────────────────────────────────────
    /// A function parameter. The `u32` is the zero-based parameter index.
    /// Algebraic rules and isel rules must not rewrite this op.
    Param(u32, Type),

    // ── Block parameters ──────────────────────────────────────────────────────
    /// A block parameter (SSA phi-like value). Fields: (block_id, param_idx, type).
    /// Distinct from Param to avoid collision with function parameters or Iconst sentinels.
    BlockParam(u32, u32, Type),

    // ── Comparison ───────────────────────────────────────────────────────────
    Icmp(CondCode),
    /// Float comparison: takes 2 float children, produces `Type::Flags`.
    Fcmp(CondCode),

    // ── Float/int conversion ───────────────────────────────────────────────
    /// Signed integer -> float. Type param is target float type (F32 or F64).
    IntToFloat(Type),
    /// Float -> signed integer (truncation). Type param is target int type (I32 or I64).
    FloatToInt(Type),
    /// F32 -> F64 extension.
    FloatExt,
    /// F64 -> F32 truncation.
    FloatTrunc,

    // ── Floating-point ───────────────────────────────────────────────────────
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fsqrt,

    // ── Conditional select ───────────────────────────────────────────────────
    /// `Select(flags, t, f)` — returns `t` if condition holds, else `f`.
    /// Select the `t` operand when `cc` holds of the flags, else `f`.
    ///
    /// The condition code rides on the node for the same reason it rides on
    /// `EffectfulOp::Branch`: flags are shared between comparisons, so the
    /// flags operand cannot say which condition this select tests. `a == b`
    /// and `a != b` set identical flags and their `Icmp` classes merge onto one
    /// shared compare; recovering the cc from that class afterwards returns
    /// whichever node came first.
    Select(CondCode),

    // ── Projections ──────────────────────────────────────────────────────────
    /// Extract first element of a Pair.
    Proj0,
    /// Extract second element of a Pair.
    Proj1,

    /// Addressing-mode node: `[base + index * scale + disp]`.
    /// `scale` must be 1, 2, 4, or 8. Use `ClassId::NONE` for absent index.
    Addr {
        scale: u8,
        disp: i32,
    },

    /// A lane-wise operation on a `V128` (`ir::vector`). After the scalar ones, for the
    /// reason `MachOp::X86Sse` is.
    Vec(VecOp),

    /// An entry of a constant table: the address of the table, then an `I64` index, which
    /// must be below 16. The address says nothing the table does not. It is an operand so
    /// that a loop can keep it in a register.
    Lookup(XorTable),

    /// The high 64 bits of the 128-bit product of two `I64`s.
    MulHi {
        signed: bool,
    },
    /// The low 64 bits of that product. This is [`PureOp::Mul`], said so that the instruction
    /// that computes `MulHi` of the same operands computes it too.
    MulLow {
        signed: bool,
    },

    /// How many bits of an integer of 32 or 64 bits are set, in its type.
    CountOnes,
}

/// x86-64 machine operations: what instruction selection produces and what
/// `lower` turns into `MachInst`. One per instruction form the backend emits.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MachOp {
    // ── x86-64 machine ops ───────────────────────────────────────────────────
    /// ALU ops that set flags — produce `Pair(childtype, Flags)`.
    X86Add,
    X86Sub,
    X86And,
    X86Or,
    X86Xor,
    X86Shl,
    X86Sar,
    X86Shr,
    /// `rol dst, cl`, as the shifts above.
    X86Rol,

    /// `bswap dst`; 1 child; produces its type. It leaves the flags alone.
    X86Bswap,

    /// `adc dst, src` and `sbb dst, src`: `(flags, a, b)`; produce `Pair(type of a, Flags)`.
    X86Adc,
    X86Sbb,
    /// The same with a baked-in second operand: `(flags, a)`.
    X86AdcI(i32),
    X86SbbI(i32),

    /// Flag-only compare with immediate — `cmp reg, imm` (or `test reg, reg` when
    /// imm is 0); 1 child; produces `Flags` directly (no `Pair`). Emitted by isel
    /// when an `Icmp` has an `Iconst` RHS that fits in i32, avoiding the
    /// destructive `mov + sub` sequence and the separate iconst materialization.
    ///
    /// `ty` is the operand's integer type — needed at lowering time because
    /// the op produces `Flags` (no size info in the dst class) and the operand
    /// may be a spill-reload vreg whose type isn't tracked in `vreg_types`.
    X86CmpI {
        imm: i32,
        ty: Type,
    },

    /// ALU op with a baked-in immediate — `add dst, imm` and friends; 1 child;
    /// produces `Pair(childtype, Flags)` exactly as the register form does, so
    /// `Proj1` of one is the same flags a register form would set.
    ///
    /// Emitted by isel when a `Proj0` of an ALU pair has an `Iconst` operand
    /// that fits in `i32`, which saves both the register the constant would
    /// occupy and the `mov` that materializes it. On 64-bit operands the
    /// immediate is sign-extended from 32 bits, which is what `i32::try_from`
    /// on the constant already guarantees.
    ///
    /// No width field, unlike `X86CmpI`: the result is a pair whose first
    /// element is the operand type, so the dst class carries the width.
    X86AddI(i32),
    X86SubI(i32),
    /// `imul dst, src, imm` -- the 3-operand signed multiply; 1 child;
    /// produces `Pair(childtype, Flags)` as the register form does.
    ///
    /// **Not two-address**, which is the whole of why it is worth a node: the
    /// register form is `mov dst, a` then `imul dst, b`, and the constant needs
    /// a `mov` of its own before either. This reads its operand and writes a
    /// different register in one instruction.
    X86ImulI(i32),
    /// `tzcnt dst, src` or `bsr dst, src`: [`PureOp::BitScan`] of 1 child; produces
    /// `Pair(childtype, Flags)`, whose flags mean nothing.
    X86BitScan(BitEnd),
    X86AndI(i32),
    X86OrI(i32),
    X86XorI(i32),

    /// `neg dst` -- `0 - x` in one instruction; 1 child; produces
    /// `Pair(childtype, Flags)` with the flags `sub` from zero would set, which
    /// is how the instruction defines them.
    X86Neg,
    /// Shift left by immediate count — `shl dst, imm`; 1 child. Free of RCX pressure.
    X86ShlImm(u8),
    /// Logical shift right by immediate count — `shr dst, imm`; 1 child.
    X86ShrImm(u8),
    /// Arithmetic shift right by immediate count — `sar dst, imm`; 1 child.
    X86SarImm(u8),

    /// Rotate left by immediate count — `rol dst, imm`; 1 child. Emitted by isel
    /// for `Or(Shl(x, k), Shr(x, w - k))` on a `w`-bit `x`, which is one
    /// instruction instead of three and leaves `x` with a single use.
    ///
    /// There is no right-rotate form: `ror k` is `rol (w - k)` in the same
    /// encoding size, and a right rotate written in the source reaches isel as
    /// the same `Or` of two shifts, whose operand order says nothing about which
    /// direction was meant.
    X86RolImm(u8),

    /// Double shift left by immediate count -- `shld dst, src, imm`; 2 children.
    /// `dst` is shifted left by `imm` and the vacated low bits are filled from
    /// the high end of `src`, which is left unchanged. Emitted by isel for
    /// `Or(Shl(x, k), Shr(y, w - k))` on `w`-bit `x` and `y`, one instruction
    /// where the shift pair is three.
    ///
    /// There is no `shrd` form: `shrd y, x, w - k` computes the same bits as
    /// `shld x, y, k`, so the two differ only in which operand the destructive
    /// form consumes, and extraction has no basis to prefer one -- both price
    /// the same and neither knows which operand dies here.
    X86ShldImm(u8),

    /// Set bit `n` of `x` -- `bts x, n`; 2 children `(x, n)`. Emitted by isel
    /// for `Or(x, Shl(1, n))`, where a variable `n` otherwise costs a constant
    /// materialization, a shift through CL and the `or` itself.
    ///
    /// x86 takes the bit index modulo the operand width, and a `1 << n` that
    /// reached here with `n` at or past the width is undefined in C, so the two
    /// agree everywhere the source is defined. There is no byte form.
    X86Bts,
    /// Clear bit `n` of `x` -- `btr x, n`; 2 children. Isel for
    /// `And(x, Xor(Shl(1, n), -1))`.
    X86Btr,
    /// Complement bit `n` of `x` -- `btc x, n`; 2 children. Isel for
    /// `Xor(x, Shl(1, n))`.
    X86Btc,

    /// The same three with a constant bit index -- `bts x, imm8`; 1 child.
    /// Emitted by isel for `Or`/`Xor`/`And` against a one-bit constant mask (or
    /// its complement) whose bit sits at 7 or above, which is where the
    /// immediate-form ALU stops reaching and the register form has to
    /// materialize the mask.
    X86BtsI(u8),
    X86BtrI(u8),
    X86BtcI(u8),

    /// `lea [base + idx]`
    X86Lea2,
    /// `lea [base + idx * scale]` — scale embedded in op
    X86Lea3 {
        scale: u8,
    },
    /// `lea [base + idx * scale + disp]`
    X86Lea4 {
        scale: u8,
        disp: i32,
    },

    /// `imul dst, src, imm` — 3-operand signed multiply; produces `Pair(<int_ty>, Flags)`.
    X86Imul3,

    /// Signed integer division: `idiv` — takes (dividend, divisor), produces
    /// `Pair(<int_ty>, <int_ty>)` where Proj0 = quotient (RAX), Proj1 = remainder (RDX).
    ///
    /// Hardware notes:
    /// - Division by zero raises SIGFPE (x86 #DE exception).
    /// - INT_MIN / -1 raises SIGFPE (overflow). Matches C undefined behavior.
    ///
    /// The operand type rides on the op because the width cannot be recovered
    /// later: `vreg_types` is built before the splitter runs, so a reload or a
    /// re-emitted copy has no entry there and lowering fell back to 64 bits. A
    /// 64-bit `idiv` reading a negative 32-bit divisor materialized by `mov
    /// ecx,imm32` divides by its zero-extension instead.
    X86Idiv(Type),

    /// Unsigned integer division: `div` — takes (dividend, divisor), produces
    /// `Pair(<int_ty>, <int_ty>)` where Proj0 = quotient (RAX), Proj1 = remainder (RDX).
    ///
    /// Hardware notes:
    /// - Division by zero raises SIGFPE (x86 #DE exception).
    ///
    /// Carries its operand type for the same reason as `X86Idiv`, and is never a
    /// byte division for the reason given in `isel::div`.
    X86Div(Type),

    /// Conditional move — `cmov(cc, flags, t, f)` → `Pair` is not produced; returns the value type.
    X86Cmov(CondCode),

    /// Set byte from flags — `setcc` → I8.
    X86Setcc(CondCode),

    /// `sbb r, r` — the carry flag broadcast over the whole register: `-CF`,
    /// so all ones below and zero at or above. Carries its result type, since
    /// its only child is `Flags` and so says nothing about the width.
    X86SbbSelf(Type),

    // ── x86-64 FP machine ops ─────────────────────────────────────────────────
    /// `addsd dst, src` — f64 + f64 → f64.
    X86Addsd,
    /// `subsd dst, src` — f64 - f64 → f64.
    X86Subsd,
    /// `mulsd dst, src` — f64 * f64 → f64.
    X86Mulsd,
    /// `divsd dst, src` — f64 / f64 → f64.
    X86Divsd,
    /// `sqrtsd dst, src` — sqrt(f64) → f64.
    X86Sqrtsd,

    /// `addss dst, src` — f32 + f32 → f32.
    X86Addss,
    /// `subss dst, src` — f32 - f32 → f32.
    X86Subss,
    /// `mulss dst, src` — f32 * f32 → f32.
    X86Mulss,
    /// `divss dst, src` — f32 / f32 → f32.
    X86Divss,
    /// `sqrtss dst, src` — sqrt(f32) → f32.
    X86Sqrtss,

    // ── x86-64 FP conversion ops ────────────────────────────────────────────────
    /// `cvtsi2sd` — signed int -> f64; 1 child (GPR), result F64.
    ///
    /// The `Type` is the *source* width and selects the 32- or 64-bit form.
    /// It must be `I32` or `I64`: the instruction has no narrower encoding, so
    /// isel sign-extends anything smaller first. Reading a 32-bit value with
    /// the 64-bit form converts the caller's leftover high bits, which SysV
    /// leaves undefined.
    X86Cvtsi2sd(Type),
    /// `cvtsi2ss` — signed int -> f32; 1 child (GPR), result F32.
    /// The `Type` is the source width; see [`MachOp::X86Cvtsi2sd`].
    X86Cvtsi2ss(Type),
    /// `cvttsd2si` — f64 -> signed int (truncation); 1 child (XMM), result = Type param.
    X86Cvttsd2si(Type),
    /// `cvttss2si` — f32 -> signed int (truncation); 1 child (XMM), result = Type param.
    X86Cvttss2si(Type),
    /// `cvtsd2ss` — f64 -> f32; 1 child (XMM), result F32.
    X86Cvtsd2ss,
    /// `cvtss2sd` — f32 -> f64; 1 child (XMM), result F64.
    X86Cvtss2sd,

    // ── x86-64 FP comparison ops (Op variants for isel) ──────────────────────
    /// `ucomisd` — compare two f64 values, sets flags; 2 children, result Flags.
    X86Ucomisd,
    /// `ucomiss` — compare two f32 values, sets flags; 2 children, result Flags.
    X86Ucomiss,
    /// `ucomisd` for a **composite** condition code; 2 children, result Flags.
    ///
    /// `OrdEq` is ordered *and* equal (`ZF=1 ∧ PF=0`) and `UnordNe` is unordered
    /// *or* not-equal (`ZF=0 ∨ PF=1`): no single `setcc`/`jcc` encodes either, so
    /// they cannot ride the shared `X86Ucomisd` node the way one-test codes do.
    /// The code rides on the node so hashconsing keeps `(OrdEq, a, b)` distinct
    /// from any other comparison of the same pair.
    X86UcomisdCc(CondCode),
    /// `ucomiss` for a composite condition code. See [`MachOp::X86UcomisdCc`].
    X86UcomissCc(CondCode),

    // ── x86-64 conversion ops ─────────────────────────────────────────────────
    /// `movsx` — sign-extend from `from` type to `to` type; 1 child.
    X86Movsx {
        from: Type,
        to: Type,
    },
    /// `movzx` — zero-extend from `from` type to `to` type; 1 child.
    X86Movzx {
        from: Type,
        to: Type,
    },
    /// Truncate from `from` type to `to` type; 1 child. Free on x86-64.
    X86Trunc {
        from: Type,
        to: Type,
    },
    /// Reinterpret bits without conversion; 1 child.
    /// - int->float or float->int: MOVQ between GPR and XMM.
    /// - same class, same size: register copy (or no-op if coalesced).
    X86Bitcast {
        from: Type,
        to: Type,
    },

    /// One SSE2 instruction on a `V128` (`ir::vector::SseOp`). Last, because
    /// a class's nodes are ordered by `Op`'s derived `Ord` and `-O0` extracts
    /// the first legal one: a variant declared mid-enum reorders every op after
    /// it and changes code that has no vector in it.
    X86Sse(SseOp),

    /// `mov dst, [table + index * width]`: a [`PureOp::Lookup`]. The memory never changes,
    /// so this is a value like any other.
    X86Lookup(XorTable),

    /// `mul` or `imul` with one operand: the 128-bit product of two `I64`s, as
    /// `Pair(I64, I64)` where Proj0 is the low half (RAX) and Proj1 the high one (RDX).
    X86MulWide {
        signed: bool,
    },

    /// A bit instruction of its children that the processor may lack; produces the type of the
    /// first one.
    X86Bits(BitInst),
    /// `test a, b`: the flags of `a & b` and no result; 2 children of `ty`; produces `Flags`.
    X86Test {
        ty: Type,
    },
    /// The same with a baked-in second operand; 1 child.
    X86TestI {
        imm: i32,
        ty: Type,
    },
}

/// Schedule-level pseudo operations.
///
/// These are neither IR nor machine instructions: they carry spill traffic,
/// barrier liveness and terminator arguments through scheduling and allocation.
/// Several define no value at all (`Op::has_no_result`), and a structure that
/// assumes an op defines one is where every bug in this area has come from.
/// How a function finds the address of a global variable or a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SymbolModel {
    /// By its distance from the code. It is in the same program or shared library.
    Direct,
    /// In the global offset table, where the program's start leaves it. It may be in another
    /// library, or nowhere if it is [weak](crate::emit::object::ObjectFile::weak_references).
    /// The linker makes this the direct form where it can.
    Got,
}

/// How a function finds a thread-local variable's distance from the thread pointer (ELF
/// Handling for Thread-Local Storage, chapter 4). Both are for a program's own code. That of
/// a shared library calls for the address, with
/// [`thread_local_addr_in_library`](crate::ir::builder::FunctionBuilder::thread_local_addr_in_library).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TlsModel {
    /// The program itself defines the variable, and the linker knows the distance.
    LocalExec,
    /// A shared library may define it, and the distance is read from a table.
    InitialExec,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PseudoOp {
    // ── Stack slot address ─────────────────────────────────────────────────────
    /// Address of stack slot N. Zero children, returns I64.
    /// Lowered to an LEA from the frame pointer.
    StackAddr(u32),

    // ── Global variable address ───────────────────────────────────────────────
    /// Address of a global variable by name. Zero children, returns I64.
    /// Lowered to LEA [RIP + symbol], or to a load from the global offset table.
    GlobalAddr(String, SymbolModel),

    /// Address of the running thread's copy of a thread-local variable. Zero children,
    /// returns I64. A function runs on one thread, so it is the same throughout.
    ThreadLocalAddr(String, TlsModel),

    // ── Load result placeholder ───────────────────────────────────────────────
    /// Placeholder node representing the result of a Load effectful op.
    /// The `u32` is a globally unique ID (from `FunctionBuilder::next_uid`) to
    /// ensure each load gets a distinct e-class. Has no children.
    LoadResult(u32, Type),

    // ── Call result placeholder ───────────────────────────────────────────────
    /// Placeholder node representing a return value of a Call effectful op.
    /// The `u32` is a globally unique ID (from `FunctionBuilder::next_uid`);
    /// the `Type` is the type of this return value, and the [`CallConv`] says which
    /// registers the call overwrites.
    ///
    /// Has no children. Cost is zero (instruction emitted by effectful lowering).
    CallResult(u32, Type, CallConv),

    /// The second value a call returns, named as `CallResult` names the first. The
    /// callee leaves it in this register.
    ///
    /// In a schedule it comes behind its call, and nothing in between writes that register.
    SecondResult(u32, Type, Reg),

    /// Placeholder node for the result of a Sync effectful op, numbered as
    /// `LoadResult` is.
    SyncResult(u32, SyncOp, Type),

    /// Pseudo-instruction for a Sync op without a result, carrying its operands.
    SyncBarrier(SyncOp),

    // ── Spill/reload pseudo-ops ──────────────────────────────────────────────
    /// GPR spill store: `operand[0]` is the VReg to spill, `i64` is the slot index.
    SpillStore(i64),
    /// GPR spill load: dst is the reload VReg, i64 is the slot index.
    SpillLoad(i64),
    /// XMM spill store: `operand[0]` is the VReg to spill, `i64` is the slot index.
    XmmSpillStore(i64),
    /// XMM spill load: dst is the reload VReg, i64 is the slot index.
    XmmSpillLoad(i64),

    /// Pseudo-instruction for Store barriers. Carries addr/val VRegs as operands
    /// so regalloc sees correct liveness. Skipped during lowering.
    StoreBarrier,

    /// Pseudo-instruction for void Call barriers (calls with no return value).
    /// Carries call-arg VRegs as operands so regalloc sees correct liveness.
    /// Skipped during lowering.
    VoidCallBarrier(CallConv),

    /// Pseudo-instruction carrying the block terminator's arguments as operands.
    /// At most one per block, always its last instruction, skipped during
    /// lowering.
    ///
    /// The payload names which terminator argument each operand is: operand `j`
    /// carries argument `arg_indices[j]`. Arguments are numbered in a single
    /// sequence per terminator -- a Jump's args in order, a Branch's `true_args`
    /// followed by its `false_args`, a Ret's value as argument 0. The indices are
    /// explicit rather than implied by position because an argument can carry no
    /// operand at all: see [`PseudoOp::TerminatorArgs`] users for slot-routed
    /// parameters, which are passed in memory and hold no register here.
    ///
    /// This exists for the same reason the barrier pseudo-ops do, and closes the
    /// same hole one level further along. Everything else a block computes flows
    /// as a VReg that the splitter rewrites, coalescing renames and liveness
    /// sees. A terminator's arguments were `ClassId`s in the CFG that no operand
    /// rewrite reached, so three passes each re-derived them from
    /// `class_to_vreg` -- one for liveness, one for emission, and the splitter,
    /// which had no operand to act on at all and could only hope a recomputed
    /// use set happened to route through its reload segments. Whenever those
    /// derivations disagreed, a terminator read a register that no longer held
    /// the value.
    ///
    /// As a real operand list the splitter can see a terminator use, spill and
    /// reload against it, and both other passes read the answer instead of
    /// recomputing it.
    TerminatorArgs(Vec<u32>),
    /// A block's conditional branch reading its condition's flags, as the last
    /// instruction of the schedule. Emits nothing: the `jcc` is the
    /// terminator's. It exists so that the read is an operand everything that
    /// walks a schedule sees -- `flags_remat` re-emits the compare when a call
    /// or any other EFLAGS write lands between the two, and
    /// `verify_flags_liveness` checks it. While the read was only in the CFG,
    /// a compare placed before a call was branched on after it, reading the
    /// call's flags.
    BranchCond,
}

/// An operation, in whichever of the three worlds it belongs to.
///
/// The split is the point: a pure IR op cannot appear where a machine op is
/// required, and a pseudo that defines no value cannot reach a structure that
/// assumes one, without the type saying so.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Op {
    Pure(PureOp),
    Mach(MachOp),
    Pseudo(PseudoOp),
}

impl From<PureOp> for Op {
    fn from(op: PureOp) -> Self {
        Op::Pure(op)
    }
}

impl From<MachOp> for Op {
    fn from(op: MachOp) -> Self {
        Op::Mach(op)
    }
}

impl From<PseudoOp> for Op {
    fn from(op: PseudoOp) -> Self {
        Op::Pseudo(op)
    }
}

impl PseudoOp {
    /// The store of a register of class `class` into frame slot `slot`.
    ///
    /// # Panics
    ///
    /// On `RegClass::Flags`, which no store can reach.
    pub fn spill_store(slot: impl Into<i64>, class: RegClass) -> Self {
        let slot = slot.into();
        match class {
            RegClass::GPR => PseudoOp::SpillStore(slot),
            RegClass::XMM => PseudoOp::XmmSpillStore(slot),
            RegClass::Flags => unreachable!("flags cannot be spilled to slot {slot}"),
        }
    }

    /// Returns the placeholders of what a call returns, with uids from `uid` on.
    pub(crate) fn call_results(uid: u32, conv: CallConv, tys: &[Type]) -> Vec<Self> {
        let placeholder = |(i, (ty, reg)): (usize, (&Type, Reg))| match i {
            0 => PseudoOp::CallResult(uid, ty.clone(), conv),
            _ => PseudoOp::SecondResult(uid + i as u32, ty.clone(), reg),
        };
        let results = tys.iter().zip(return_regs(tys));
        results.enumerate().map(placeholder).collect()
    }

    /// The load of frame slot `slot` into a register of class `class`.
    ///
    /// # Panics
    ///
    /// On `RegClass::Flags`, which no load can fill.
    pub fn spill_load(slot: impl Into<i64>, class: RegClass) -> Self {
        let slot = slot.into();
        match class {
            RegClass::GPR => PseudoOp::SpillLoad(slot),
            RegClass::XMM => PseudoOp::XmmSpillLoad(slot),
            RegClass::Flags => unreachable!("flags cannot be reloaded from slot {slot}"),
        }
    }

    /// Whether this pseudo takes no register, because it names no value.
    ///
    /// Only a pseudo can answer anything but `false`, which is why the predicate
    /// lives here rather than on `Op`: a pure or machine op is an expression and
    /// always defines something. Every bug in this area has been a structure that
    /// assumed otherwise -- a phantom `dst` taking a colour, a marker's position
    /// read as a def point.
    pub fn defines_no_value(&self) -> bool {
        matches!(
            self,
            PseudoOp::StoreBarrier
                | PseudoOp::SyncBarrier(_)
                | PseudoOp::VoidCallBarrier(..)
                | PseudoOp::TerminatorArgs(_)
                | PseudoOp::BranchCond
                // A spill store writes memory. Its consumers read the slot back
                // through a `SpillLoad`, never its `dst`.
                | PseudoOp::SpillStore(_)
                | PseudoOp::XmmSpillStore(_)
        )
    }
}

impl Op {
    /// Whether this op only *names* a value something else already placed.
    ///
    /// A block parameter is written by the phi copies on the edge and a
    /// function parameter by the caller, so both hold their register before the
    /// block's first instruction runs. The marker says where the value is
    /// named, and the scheduler puts it wherever the dependence order allows --
    /// so the value is live from block entry to its marker and interferes with
    /// everything the block names over that run, which a backward liveness scan
    /// starting at the marker does not see.
    pub fn is_param_marker(&self) -> bool {
        matches!(
            self,
            Op::Pure(PureOp::BlockParam(..)) | Op::Pure(PureOp::Param(..))
        )
    }

    /// The frame slot this stores to or loads from, for spill traffic.
    pub fn spill_slot(&self) -> Option<i64> {
        match *self {
            Op::Pseudo(
                PseudoOp::SpillStore(slot)
                | PseudoOp::SpillLoad(slot)
                | PseudoOp::XmmSpillStore(slot)
                | PseudoOp::XmmSpillLoad(slot),
            ) => Some(slot),
            _ => None,
        }
    }

    pub fn is_spill_store(&self) -> bool {
        matches!(
            self,
            Op::Pseudo(PseudoOp::SpillStore(_) | PseudoOp::XmmSpillStore(_))
        )
    }

    pub fn is_spill_load(&self) -> bool {
        matches!(
            self,
            Op::Pseudo(PseudoOp::SpillLoad(_) | PseudoOp::XmmSpillLoad(_))
        )
    }

    /// The machine code this stands in the schedule for, if it does.
    pub fn machine_code(&self) -> Option<AsmOp> {
        match self {
            Op::Pseudo(
                PseudoOp::SyncResult(_, SyncOp::Asm(asm), _)
                | PseudoOp::SyncBarrier(SyncOp::Asm(asm)),
            ) => Some(*asm),
            _ => None,
        }
    }

    /// Whether this stands in the schedule for a call.
    pub fn is_call(&self) -> bool {
        self.call_conv().is_some()
    }

    /// The convention of the call this stands for.
    pub fn call_conv(&self) -> Option<CallConv> {
        match self {
            Op::Pseudo(PseudoOp::CallResult(_, _, conv) | PseudoOp::VoidCallBarrier(conv)) => {
                Some(*conv)
            }
            _ => None,
        }
    }

    /// Whether this is the placeholder of a value a call returns.
    pub fn is_call_result(&self) -> bool {
        matches!(
            self,
            Op::Pseudo(PseudoOp::CallResult(..) | PseudoOp::SecondResult(..))
        )
    }

    /// Whether this takes one result out of an instruction that has two.
    pub fn is_projection(&self) -> bool {
        matches!(self, Op::Pure(PureOp::Proj0 | PureOp::Proj1))
    }

    /// Whether this stands in the schedule for an effectful op of the CFG.
    pub fn is_barrier(&self) -> bool {
        matches!(
            self,
            Op::Pseudo(
                PseudoOp::LoadResult(_, _)
                    | PseudoOp::CallResult(..)
                    | PseudoOp::StoreBarrier
                    | PseudoOp::SyncResult(..)
                    | PseudoOp::SyncBarrier(_)
                    | PseudoOp::VoidCallBarrier(..)
            )
        )
    }

    /// Whether this op defines nothing, so its `dst` names no value.
    ///
    /// The barrier pseudo-ops exist to carry operands into liveness and are
    /// skipped during lowering; nothing ever reads what they "define". Their
    /// `dst` must therefore take no interference edges and count for no
    /// pressure. Left in, it is a value the allocator has to colour at the
    /// widest point in the block -- a terminator's argument list is the whole
    /// parallel copy, so the phantom is the difference between fitting the
    /// budget and overshooting it by one.
    pub fn has_no_result(&self) -> bool {
        match self {
            Op::Pseudo(p) => p.defines_no_value(),
            // A pure or machine op is an expression: it always names a value.
            Op::Pure(_) | Op::Mach(_) => false,
        }
    }

    /// Whether this op leaves its result in fixed physical registers rather than
    /// in the VReg it defines.
    ///
    /// A division writes its quotient to RAX and its remainder to RDX. The pair
    /// VReg names the two together and holds neither, and only the projections
    /// adjacent to the division read those registers -- so it needs no colour of
    /// its own, and a slot saving it would store a register that never held it.
    /// Spilling it is worse than wasteful: the reload renames the operand the
    /// projections are recognised by, and a projection that is no longer read as
    /// a division's becomes an ordinary register copy out of the pair.
    pub fn result_in_fixed_regs(&self) -> bool {
        self.uses_rax_rdx()
    }

    /// Whether this is scalar float arithmetic, which can take its second operand from
    /// memory (`emit::mem_fold`).
    pub fn is_scalar_float_arithmetic(&self) -> bool {
        matches!(
            self,
            Op::Mach(
                MachOp::X86Addsd
                    | MachOp::X86Subsd
                    | MachOp::X86Mulsd
                    | MachOp::X86Divsd
                    | MachOp::X86Addss
                    | MachOp::X86Subss
                    | MachOp::X86Mulss
                    | MachOp::X86Divss
            )
        )
    }

    /// The type of each half this op leaves in RAX and RDX, where it is one that does: a
    /// division its quotient and remainder, a wide multiply the halves of its product.
    pub fn rax_rdx_halves(&self) -> Option<&Type> {
        match self {
            Op::Mach(MachOp::X86Idiv(ty) | MachOp::X86Div(ty)) => Some(ty),
            Op::Mach(MachOp::X86MulWide { .. }) => Some(&Type::I64),
            _ => None,
        }
    }

    /// Whether this op takes its first operand in RAX and leaves results in RAX and RDX.
    pub fn uses_rax_rdx(&self) -> bool {
        self.rax_rdx_halves().is_some()
    }

    /// Whether this op lowers to one instruction that reads every operand
    /// before it writes its result, so the result may take the register of any
    /// operand that dies at it.
    ///
    /// `imul dst, src, imm` is one such instruction and is not named here:
    /// `emit::const_mul` may replace it by a shift and an addition that reads
    /// `src` after `dst` is written.
    ///
    /// `lea` is three-address: `lea rax, [rax + 128]` is one instruction that
    /// reads `rax` and then writes it. Without this the allocator gives the
    /// result an edge to every value live before it, operands included, and a
    /// pointer stepped as `p + 128` around a loop can never share `p`'s
    /// register, which costs a copy on every back edge. A two-address op is
    /// the other case and has its own rule ([`Op::two_address_src`]): lowering
    /// writes its result with a copy from the first operand before the
    /// instruction reads the second, so only the first qualifies there.
    pub fn reads_operands_before_writing(&self) -> bool {
        matches!(
            self,
            Op::Pure(PureOp::Addr { .. })
                | Op::Mach(
                    MachOp::X86Lea2
                        | MachOp::X86Lea3 { .. }
                        | MachOp::X86Lea4 { .. }
                        | MachOp::X86Movsx { .. }
                        | MachOp::X86Movzx { .. }
                )
        )
    }

    /// The operand index this op's result must share a register with, if any.
    ///
    /// x86 ALU and SSE arithmetic is two-address: `add dst, src` reads and
    /// writes `dst`. `lower` honours that by emitting `mov dst, operand[0]`
    /// whenever the allocator did not give the result its first operand's
    /// register, so every op named here costs a copy unless the two are
    /// coloured alike.
    ///
    /// The allocator reads this to bias its colouring toward the register the
    /// result wants. That is why the answer lives on the op rather than in
    /// either pass: lowering and the allocator disagreeing about which operand
    /// is destructive means a copy nobody planned, or a copy planned and never
    /// emitted.
    pub fn two_address_src(&self) -> Option<usize> {
        if let Op::Mach(MachOp::X86Sse(sse)) = self {
            return sse.is_two_address().then_some(0);
        }
        // `cmov dst, src` leaves `dst` alone when the condition fails, so the
        // result starts as the false value.
        if self.is_cmov() {
            return Some(2);
        }
        // The flags come first.
        if matches!(
            self,
            Op::Mach(MachOp::X86Adc | MachOp::X86Sbb | MachOp::X86AdcI(_) | MachOp::X86SbbI(_))
        ) {
            return Some(1);
        }
        matches!(
            self,
            Op::Mach(
                MachOp::X86Add
                    | MachOp::X86Sub
                    | MachOp::X86Imul3
                    | MachOp::X86And
                    | MachOp::X86Or
                    | MachOp::X86Xor
                    | MachOp::X86AddI(_)
                    | MachOp::X86SubI(_)
                    | MachOp::X86AndI(_)
                    | MachOp::X86OrI(_)
                    | MachOp::X86XorI(_)
                    | MachOp::X86Shl
                    | MachOp::X86Shr
                    | MachOp::X86Sar
                    | MachOp::X86Rol
                    | MachOp::X86Bswap
                    | MachOp::X86ShlImm(_)
                    | MachOp::X86ShrImm(_)
                    | MachOp::X86SarImm(_)
                    | MachOp::X86Neg
                    | MachOp::X86RolImm(_)
                    | MachOp::X86ShldImm(_)
                    | MachOp::X86Bts
                    | MachOp::X86Btr
                    | MachOp::X86Btc
                    | MachOp::X86BtsI(_)
                    | MachOp::X86BtrI(_)
                    | MachOp::X86BtcI(_)
                    | MachOp::X86Addsd
                    | MachOp::X86Subsd
                    | MachOp::X86Mulsd
                    | MachOp::X86Divsd
                    | MachOp::X86Addss
                    | MachOp::X86Subss
                    | MachOp::X86Mulss
                    | MachOp::X86Divss
            )
        )
        .then_some(0)
    }

    /// The other operand this two-address op's result could start as, when the
    /// op can be said with the two traded: the integer ALU ops whose result does
    /// not depend on operand order, and `cmov`, which trades its values by
    /// negating its condition. The SSE float ones are left out because x86 picks
    /// which NaN payload `addsd` returns by operand position.
    ///
    /// The allocator reads this to let the result reuse *either* operand's
    /// register, whichever dies, and `lower` swaps the operands to match.
    /// Extraction cannot see which order will be cheaper -- that depends on
    /// liveness -- so without it, which of `add(a, b)` and `add(b, a)` won a cost
    /// tie decided whether a copy was emitted.
    pub fn swapped_two_address_src(&self) -> Option<usize> {
        let swaps = match self {
            Op::Mach(MachOp::X86Sse(sse)) => sse.commutes(),
            Op::Mach(
                MachOp::X86Add | MachOp::X86Imul3 | MachOp::X86And | MachOp::X86Or | MachOp::X86Xor,
            ) => true,
            _ => self.is_cmov(),
        };
        swaps.then_some(1)
    }

    fn is_cmov(&self) -> bool {
        matches!(self, Op::Mach(MachOp::X86Cmov(_)))
    }

    /// Whether this op's result *is* the flags, rather than a value in a
    /// register.
    ///
    /// The ops whose `result_type` is `Type::Flags`. A pair-producing op whose
    /// second element is flags is not one of these -- the pair is a real value
    /// and it is the `Proj1` that names the flags.
    pub fn produces_flags(&self) -> bool {
        matches!(
            self,
            Op::Pure(PureOp::Icmp(_))
                | Op::Pure(PureOp::Fcmp(_) | PureOp::ArithFlags(_))
                | Op::Mach(MachOp::X86CmpI { .. })
                | Op::Mach(MachOp::X86Test { .. } | MachOp::X86TestI { .. })
                | Op::Mach(MachOp::X86Ucomisd)
                | Op::Mach(MachOp::X86Ucomiss)
                | Op::Mach(MachOp::X86UcomisdCc(_))
                | Op::Mach(MachOp::X86UcomissCc(_))
        )
    }

    /// Returns true if this op can be cheaply recomputed instead of spilled.
    ///
    /// These ops take no operands and recompute their value from nothing, so a
    /// copy of one is as good as the original wherever it is placed. `Fconst`
    /// costs two instructions (`movabs` into the scratch GPR, then `movq` into
    /// an XMM) and still qualifies. A constant vector is loaded from memory, as a reload of
    /// it would be, and needs no store.
    ///
    /// Cheapness is NOT the test, which is the mistake this predicate exists to
    /// prevent. `BlockParam`, `Param`, `CallResult` and `LoadResult` are leaves
    /// of cost ~0, but their value is already in a register at one particular
    /// point -- put there by a predecessor's phi copy, by the caller, or by the
    /// instruction before -- and re-emitting the pseudo-op mints a VReg that no
    /// instruction ever writes.
    pub fn is_rematerializable(&self) -> bool {
        matches!(
            self,
            Op::Pure(PureOp::Iconst(_, _))
                | Op::Pure(PureOp::Fconst(_, _))
                | Op::Mach(MachOp::X86Sse(SseOp::Const(_) | SseOp::TwiceConst(_)))
                | Op::Pseudo(PseudoOp::StackAddr(_))
                | Op::Pseudo(PseudoOp::GlobalAddr(..))
                | Op::Pseudo(PseudoOp::ThreadLocalAddr(..))
        )
    }
}

#[cfg(test)]
mod tests;
