//! Lane-wise operations on a `V128`.
//!
//! [`Type::V128`] is 128 bits with no element type; every operation that cares
//! how the bits divide says so with a [`Lanes`]. Two layers, as for scalars:
//! [`VecOp`] is what a value *is* (`PureOp::Vec`), which the e-graph's rules
//! rewrite, and [`SseOp`] is one SSE2 instruction (`MachOp::X86Sse`), which
//! instruction selection chooses. SSE2 is architectural on x86-64. What takes
//! more (`CpuFeatures`) is offered by the rules where the processor has it.
//!
//! A [`Type::V256`] is two `V128` side by side, and an operation on one is the same
//! operation on each half ([`VecOp::is_by_halves`]).
//!
//! The primitives are small on purpose. A splat or a horizontal sum is several
//! instructions, and the middle of one needs a second XMM register; built from
//! these ops in the IR, the allocator provides it, and every step is a node the
//! rules and extraction can see.

use crate::ir::types::Type;

/// How an operation divides a `V128` into lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Lanes {
    I8x16,
    I16x8,
    I32x4,
    I64x2,
}

impl Lanes {
    pub const ALL: [Lanes; 4] = [Lanes::I8x16, Lanes::I16x8, Lanes::I32x4, Lanes::I64x2];

    pub fn lane_bits(self) -> u32 {
        match self {
            Lanes::I8x16 => 8,
            Lanes::I16x8 => 16,
            Lanes::I32x4 => 32,
            Lanes::I64x2 => 64,
        }
    }

    pub fn count(self) -> u32 {
        128 / self.lane_bits()
    }

    /// The scalar type one lane holds.
    pub fn lane_type(self) -> Type {
        match self {
            Lanes::I8x16 => Type::I8,
            Lanes::I16x8 => Type::I16,
            Lanes::I32x4 => Type::I32,
            Lanes::I64x2 => Type::I64,
        }
    }

    /// The lanes a scalar integer type fills a vector with.
    pub fn of(ty: &Type) -> Option<Lanes> {
        match ty {
            Type::I8 => Some(Lanes::I8x16),
            Type::I16 => Some(Lanes::I16x8),
            Type::I32 => Some(Lanes::I32x4),
            Type::I64 => Some(Lanes::I64x2),
            _ => None,
        }
    }

    /// The lanes as wide as a scalar type, integer or float. A load, a store or a
    /// shuffle moves the bits and does not ask which.
    pub fn holding(ty: &Type) -> Option<Lanes> {
        Lanes::of(ty).or_else(|| FloatLanes::of(ty).map(FloatLanes::lanes))
    }

    /// `b`, `w`, `d`, `q`: the suffix SSE mnemonics give the lane width.
    pub fn suffix(self) -> char {
        match self {
            Lanes::I8x16 => 'b',
            Lanes::I16x8 => 'w',
            Lanes::I32x4 => 'd',
            Lanes::I64x2 => 'q',
        }
    }

    /// The value of a constant vector with every lane `v`, truncated to the
    /// lane width.
    pub fn splat_bits(self, v: i64) -> u128 {
        let bits = self.lane_bits();
        let lane = (v as u128) & ((1u128 << bits) - 1);
        (0..self.count()).fold(0, |acc, i| acc | (lane << (i * bits)))
    }

    /// `{0, 1, 2, ...}`: the offset of each lane from the first, which an
    /// induction variable splatted across a vector needs added.
    pub fn iota_bits(self) -> u128 {
        let bits = self.lane_bits();
        (0..self.count()).fold(0, |acc, i| acc | ((i as u128) << (i * bits)))
    }
}

/// How an operation on floats divides a `V128`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FloatLanes {
    F32x4,
    F64x2,
}

impl FloatLanes {
    pub fn of(ty: &Type) -> Option<FloatLanes> {
        match ty {
            Type::F32 => Some(FloatLanes::F32x4),
            Type::F64 => Some(FloatLanes::F64x2),
            _ => None,
        }
    }

    /// The integer lanes of the same width, which a comparison's mask is in.
    pub fn lanes(self) -> Lanes {
        match self {
            FloatLanes::F32x4 => Lanes::I32x4,
            FloatLanes::F64x2 => Lanes::I64x2,
        }
    }

    /// The scalar type one lane holds.
    pub fn lane_type(self) -> Type {
        match self {
            FloatLanes::F32x4 => Type::F32,
            FloatLanes::F64x2 => Type::F64,
        }
    }

    /// `ps` or `pd`: the suffix SSE mnemonics give the lane type.
    pub fn suffix(self) -> &'static str {
        match self {
            FloatLanes::F32x4 => "ps",
            FloatLanes::F64x2 => "pd",
        }
    }
}

/// Arithmetic on two floats, scalar or lane by lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FloatOp {
    Add,
    Sub,
    Mul,
    Div,
    /// `a < b ? a : b`, so `b` where either is a NaN or both are zeros.
    Min,
    /// `a > b ? a : b`, so `b` where either is a NaN or both are zeros.
    Max,
}

impl FloatOp {
    pub fn name(self) -> &'static str {
        match self {
            FloatOp::Add => "add",
            FloatOp::Sub => "sub",
            FloatOp::Mul => "mul",
            FloatOp::Div => "div",
            FloatOp::Min => "min",
            FloatOp::Max => "max",
        }
    }
}

/// A comparison of two floats. The first three are false of a NaN. The negations are
/// left out, since a mask can be read the other way round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FloatCmp {
    Eq,
    Lt,
    Le,
    /// Either operand is a NaN.
    Unordered,
}

impl FloatCmp {
    /// `cmpps`'s immediate, and the name it is written with.
    pub fn predicate(self) -> (u8, &'static str) {
        match self {
            FloatCmp::Eq => (0, "eq"),
            FloatCmp::Lt => (1, "lt"),
            FloatCmp::Le => (2, "le"),
            FloatCmp::Unordered => (3, "unord"),
        }
    }
}

/// The lesser or the greater of two integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IntExtreme {
    pub is_max: bool,
    pub is_signed: bool,
}

impl IntExtreme {
    /// Whether SSE2 has the instruction for `lanes`. SSE4.1 has the others up to 32 bits.
    pub fn is_in_sse2(self, lanes: Lanes) -> bool {
        match lanes {
            Lanes::I8x16 => !self.is_signed,
            Lanes::I16x8 => self.is_signed,
            Lanes::I32x4 | Lanes::I64x2 => false,
        }
    }

    /// `pmaxsd` without its lanes' suffix, and the like.
    pub fn name(self) -> &'static str {
        match (self.is_max, self.is_signed) {
            (true, true) => "pmaxs",
            (true, false) => "pmaxu",
            (false, true) => "pmins",
            (false, false) => "pminu",
        }
    }
}

/// A lane-wise vector value, before instruction selection.
///
/// Operands are `V128` unless a variant says otherwise. Arithmetic wraps per
/// lane, as the scalar ops wrap per value.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VecOp {
    /// A constant; lane 0 is the low bits.
    Const(u128),
    /// Every lane the scalar operand, truncated to the lane width. The operand
    /// is an integer of the lane's width or wider.
    Splat(Lanes),
    /// The scalar operand in lane 0 and zeros above it. Lanes of 32 and 64 bits
    /// only, which `movd` and `movq` move.
    Insert0(Lanes),
    Add(Lanes),
    Sub(Lanes),
    /// The low half of each lane's product.
    Mul(Lanes),
    And,
    Or,
    Xor,
    /// Each lane shifted left by the amount.
    Shl(Lanes, u8),
    /// Each lane shifted right, filling with zeros.
    Shr(Lanes, u8),
    /// Each lane shifted right, filling with its sign.
    Sar(Lanes, u8),
    /// The sum of each half's eight bytes, zero-extended, in that half's 64-bit
    /// lane: `psadbw` against zero.
    SumBytes,
    /// The four dwords rearranged: lane `i` of the result is lane
    /// `(imm >> 2*i) & 3` of the operand. `pshufd`.
    Shuffle32(u8),
    /// Lane 0 as a scalar of the lane type.
    Extract0(Lanes),
    /// The sum of each adjacent pair of 16-bit lanes, sign-extended, in a
    /// 32-bit lane: `pmaddwd` against a vector of ones.
    SumWordPairs,
    /// The even-numbered lanes of the first operand, then those of the second:
    /// `{a0, a2, ..., b0, b2, ...}`. Lanes of 32 and 64 bits only: SSE2 has no
    /// shuffle that picks narrower ones. The same goes for [`VecOp::Odds`].
    Evens(Lanes),
    /// The odd-numbered lanes of the first operand, then those of the second.
    Odds(Lanes),
    /// The low halves of the two operands, lane by lane alternately:
    /// `{a0, b0, a1, b1, ...}`.
    InterleaveLow(Lanes),
    /// The high halves, alternately: `{a(n/2), b(n/2), ...}`.
    InterleaveHigh(Lanes),
    /// The lanes of the first operand, then those of the second, at half the width: 16-bit
    /// lanes, signed, clamped to an unsigned byte, or 32-bit lanes clamped to a signed
    /// 16-bit one. SSE2 has these two.
    Pack(Lanes),
    /// The unsigned 64-bit products of the two operands' 32-bit lanes 0 and
    /// 2, as two 64-bit lanes: `pmuludq`.
    MulEvenU32,
    /// All ones in each lane where the operands are equal, else zero. Lanes of
    /// up to 32 bits, as [`VecOp::Gt`]: SSE2 compares no wider ones.
    Eq(Lanes),
    /// All ones in each lane where the first operand is greater, signed.
    Gt(Lanes),
    /// The bits of the second operand the first does not have: `!a & b`.
    AndNot,
    /// Every lane the scalar float operand.
    SplatFloat(FloatLanes),
    Float(FloatOp, FloatLanes),
    /// All ones in each lane where the comparison holds, else zero.
    FloatCmp(FloatCmp, FloatLanes),
    /// The signed 32-bit lanes as floats: all four of them, or the low two as 64-bit ones.
    IntsToFloats(FloatLanes),
    /// Lanes of up to 32 bits, where the processor has the instruction.
    Extreme(IntExtreme, Lanes),
    /// A `V256` with the operand, a `V128`, in both halves.
    Twice,
    /// The `V256` of two `V128`, the first in the lower half.
    Join,
    /// The lower half of a `V256`.
    LowHalf,
    /// The upper half of a `V256`.
    HighHalf,
}

impl VecOp {
    /// Whether it does to each half of a `V256` what it does to a `V128`. The others are of a
    /// scalar, make their value from nothing, or are of one width.
    pub fn is_by_halves(&self) -> bool {
        !matches!(
            self,
            VecOp::Const(_)
                | VecOp::Splat(_)
                | VecOp::SplatFloat(_)
                | VecOp::Insert0(_)
                | VecOp::Extract0(_)
                | VecOp::IntsToFloats(FloatLanes::F64x2)
                | VecOp::Twice
                | VecOp::Join
                | VecOp::LowHalf
                | VecOp::HighHalf
        )
    }

    /// The type this op produces from its operands' types, checking them.
    pub fn result_type(&self, child_types: &[Type]) -> Type {
        if self.is_by_halves() && child_types.first() == Some(&Type::V256) {
            let halves = vec![Type::V128; child_types.len()];
            assert!(
                child_types.iter().all(|t| *t == Type::V256),
                "{self:?} takes operands of one width, got {child_types:?}"
            );
            self.result_type(&halves);
            return Type::V256;
        }
        let expect = |n: usize| {
            assert_eq!(
                child_types.len(),
                n,
                "{self:?} takes {n} operand(s), got {child_types:?}"
            );
        };
        let all_v128 = || {
            assert!(
                child_types.iter().all(|t| *t == Type::V128),
                "{self:?} takes V128 operands, got {child_types:?}"
            );
        };
        match self {
            VecOp::Const(_) => {
                expect(0);
                Type::V128
            }
            VecOp::Splat(lanes) | VecOp::Insert0(lanes) => {
                expect(1);
                assert!(
                    child_types[0].is_integer() && child_types[0].bit_width() >= lanes.lane_bits(),
                    "{self:?} takes an integer at least a lane wide, got {:?}",
                    child_types[0]
                );
                Type::V128
            }
            VecOp::SplatFloat(lanes) => {
                expect(1);
                assert!(
                    child_types[0] == lanes.lane_type(),
                    "{self:?} takes its lane type, got {:?}",
                    child_types[0]
                );
                Type::V128
            }
            VecOp::Add(_)
            | VecOp::Sub(_)
            | VecOp::Mul(_)
            | VecOp::Float(..)
            | VecOp::FloatCmp(..)
            | VecOp::And
            | VecOp::Or
            | VecOp::Xor
            | VecOp::Evens(_)
            | VecOp::Odds(_)
            | VecOp::InterleaveLow(_)
            | VecOp::InterleaveHigh(_)
            | VecOp::Pack(_)
            | VecOp::MulEvenU32
            | VecOp::Eq(_)
            | VecOp::Gt(_)
            | VecOp::Extreme(..)
            | VecOp::AndNot => {
                expect(2);
                all_v128();
                Type::V128
            }
            VecOp::Shl(..)
            | VecOp::Shr(..)
            | VecOp::Sar(..)
            | VecOp::SumBytes
            | VecOp::SumWordPairs
            | VecOp::Shuffle32(_)
            | VecOp::IntsToFloats(_) => {
                expect(1);
                all_v128();
                Type::V128
            }
            VecOp::Twice => {
                expect(1);
                all_v128();
                Type::V256
            }
            VecOp::Join => {
                expect(2);
                all_v128();
                Type::V256
            }
            VecOp::LowHalf | VecOp::HighHalf => {
                assert_eq!(child_types, [Type::V256], "{self:?} takes a V256");
                Type::V128
            }
            VecOp::Extract0(lanes) => {
                expect(1);
                all_v128();
                lanes.lane_type()
            }
        }
    }
}

/// One SSE2 instruction, as instruction selection chooses it.
///
/// The two-operand forms are two-address (`dst = dst op src`), as every
/// legacy-encoded SSE instruction is.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SseOp {
    /// `movdqu` from a 16-byte constant in `.rodata`.
    Const(u128),
    Padd(Lanes),
    Psub(Lanes),
    /// `pmullw`: the only lane multiply SSE2 has.
    Pmullw,
    Pand,
    Por,
    Pxor,
    /// `psadbw`: against the second operand, which is zero when this is a sum.
    Psadbw,
    /// `punpckl{bw,wd,dq,qdq}`: interleave the two operands' low halves.
    Punpckl(Lanes),
    /// `psll{w,d,q}` by an immediate. No byte form exists.
    PsllI(Lanes, u8),
    /// `psrl{w,d,q}` by an immediate.
    PsrlI(Lanes, u8),
    /// `psra{w,d}` by an immediate.
    PsraI(Lanes, u8),
    /// `pshufd` by an immediate; not two-address.
    Pshufd(u8),
    /// `movd`/`movq` from a GPR into lane 0, zeroing the rest.
    FromGpr(Lanes),
    /// `movd`/`movq` from lane 0 into a GPR.
    ToGpr(Lanes),
    /// `pmaddwd`: each 16-bit lane multiplied by the other operand's, signed,
    /// and adjacent products summed into a 32-bit lane.
    Pmaddwd,
    /// `punpckh{bw,wd,dq,qdq}`: interleave the two operands' high halves.
    Punpckh(Lanes),
    /// `shufps` by an immediate: lanes 0 and 1 from the first operand, 2 and 3
    /// from the second.
    Shufps(u8),
    /// `pmuludq`: unsigned products of 32-bit lanes 0 and 2, 64 bits each.
    Pmuludq,
    /// `packuswb` for 16-bit lanes, `packssdw` for 32-bit ones.
    Pack(Lanes),
    /// `pcmpeq{b,w,d}`: a mask of the equal lanes.
    Pcmpeq(Lanes),
    /// `pcmpgt{b,w,d}`: a mask of the lanes where the first operand is greater,
    /// signed.
    Pcmpgt(Lanes),
    /// `pandn`: `!dst & src`.
    Pandn,
    /// `addps`, `mulpd` and the like.
    Float(FloatOp, FloatLanes),
    /// `cmpps`, `cmppd`.
    FloatCmp(FloatCmp, FloatLanes),
    /// `cvtdq2ps`, `cvtdq2pd`; not two-address.
    IntsToFloats(FloatLanes),
    /// `pmins{b,w,d}` and the like.
    Extreme(IntExtreme, Lanes),
    /// `pmulld`: the low half of each 32-bit lane's product. SSE4.1.
    Pmulld,
    /// `vbroadcasti128` from a 16-byte constant in `.rodata`.
    TwiceConst(u128),
    /// `vinserti128` of the operand above itself.
    Twice,
    /// `vinserti128` of the second operand above the first.
    Join,
    /// `vmovdqa` of the lower half.
    LowHalf,
    /// `vextracti128` of the upper half.
    HighHalf,
    /// `vpbroadcast{b,w,d,q}`: lane 0 in every lane of 32 bytes.
    Broadcast(Lanes),
}

impl SseOp {
    /// How many operands it reads.
    pub fn arity(&self) -> usize {
        match self {
            SseOp::Const(_) | SseOp::TwiceConst(_) => 0,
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
            | SseOp::Pack(_)
            | SseOp::Pmuludq
            | SseOp::Pcmpeq(_)
            | SseOp::Pcmpgt(_)
            | SseOp::Float(..)
            | SseOp::FloatCmp(..)
            | SseOp::Extreme(..)
            | SseOp::Pmulld
            | SseOp::Join
            | SseOp::Pandn => 2,
            SseOp::PsllI(..)
            | SseOp::PsrlI(..)
            | SseOp::PsraI(..)
            | SseOp::Pshufd(_)
            | SseOp::IntsToFloats(_)
            | SseOp::FromGpr(_)
            | SseOp::Twice
            | SseOp::LowHalf
            | SseOp::HighHalf
            | SseOp::Broadcast(_)
            | SseOp::ToGpr(_) => 1,
        }
    }

    /// Whether the result overwrites operand 0, as `dst = dst op src`. The
    /// one-operand shifts are two-address too: `psllw xmm, imm` shifts in
    /// place.
    pub fn is_two_address(&self) -> bool {
        !matches!(
            self,
            SseOp::Const(_)
                | SseOp::TwiceConst(_)
                | SseOp::Twice
                | SseOp::Join
                | SseOp::LowHalf
                | SseOp::HighHalf
                | SseOp::Broadcast(_)
                | SseOp::Pshufd(_)
                | SseOp::IntsToFloats(_)
                | SseOp::FromGpr(_)
                | SseOp::ToGpr(_)
        )
    }

    /// Whether the two operands may trade places. No float operation's do: of two NaNs
    /// the result is the first.
    pub fn commutes(&self) -> bool {
        matches!(
            self,
            SseOp::Padd(_)
                | SseOp::Pmullw
                | SseOp::Pand
                | SseOp::Por
                | SseOp::Pxor
                | SseOp::Psadbw
                | SseOp::Pmaddwd
                | SseOp::Pmuludq
                | SseOp::Pcmpeq(_)
                | SseOp::Extreme(..)
                | SseOp::Pmulld
        )
    }

    /// The type of the result, where the first operand is of type `first`. An instruction
    /// on two vectors of 32 bytes is the one on two of 16.
    pub fn result_type(&self, first: Option<&Type>) -> Type {
        match self {
            SseOp::ToGpr(lanes) => lanes.lane_type(),
            SseOp::TwiceConst(_) | SseOp::Twice | SseOp::Join | SseOp::Broadcast(_) => Type::V256,
            SseOp::LowHalf | SseOp::HighHalf => Type::V128,
            _ if first == Some(&Type::V256) => Type::V256,
            _ => Type::V128,
        }
    }

    /// The register class the operands are read from, where it differs from
    /// the result's: `movd` into a vector reads a GPR, and out of one writes it.
    pub fn reads_gpr(&self) -> bool {
        matches!(self, SseOp::FromGpr(_))
    }

    /// `(latency, reciprocal throughput, encoded bytes)` on Zen 3, for the
    /// cost model. The constant is a load from `.rodata`: L1 latency, and a
    /// RIP-relative operand's four displacement bytes.
    pub fn cost(&self) -> (f64, f64, f64) {
        match self {
            SseOp::Const(_) | SseOp::TwiceConst(_) => (4.0, 0.5, 8.0),
            SseOp::Twice | SseOp::Join => (1.0, 0.5, 6.0),
            SseOp::Broadcast(_) => (1.0, 0.5, 5.0),
            SseOp::LowHalf => (0.0, 0.25, 4.0),
            SseOp::HighHalf => (1.0, 1.0, 6.0),
            SseOp::Padd(_)
            | SseOp::Psub(_)
            | SseOp::Pand
            | SseOp::Por
            | SseOp::Pxor
            | SseOp::Pcmpeq(_)
            | SseOp::Pcmpgt(_)
            | SseOp::Pandn => (1.0, 0.33, 4.0),
            SseOp::Extreme(..) => (1.0, 0.33, 5.0),
            SseOp::Pmulld => (3.0, 0.5, 5.0),
            SseOp::Pmullw => (3.0, 0.5, 4.0),
            SseOp::Float(op, lanes) => match (op, lanes) {
                (FloatOp::Div, FloatLanes::F32x4) => (10.5, 3.5, 3.0),
                (FloatOp::Div, FloatLanes::F64x2) => (13.0, 5.0, 4.0),
                (FloatOp::Min | FloatOp::Max, _) => (1.0, 0.5, 3.0),
                _ => (3.0, 0.5, 3.0),
            },
            SseOp::FloatCmp(..) => (1.0, 0.5, 4.0),
            SseOp::IntsToFloats(FloatLanes::F32x4) => (3.0, 0.5, 3.0),
            SseOp::IntsToFloats(FloatLanes::F64x2) => (4.0, 1.0, 4.0),
            SseOp::Psadbw => (3.0, 1.0, 4.0),
            SseOp::Pmaddwd | SseOp::Pmuludq => (3.0, 0.5, 4.0),
            SseOp::Punpckl(_) | SseOp::Punpckh(_) | SseOp::Shufps(_) | SseOp::Pack(_) => {
                (1.0, 0.5, 4.0)
            }
            SseOp::PsllI(..) | SseOp::PsrlI(..) | SseOp::PsraI(..) => (1.0, 0.5, 5.0),
            SseOp::Pshufd(_) => (1.0, 0.5, 5.0),
            SseOp::FromGpr(_) | SseOp::ToGpr(_) => (3.0, 1.0, 4.0),
        }
    }

    /// The mnemonic, for IR dumps.
    pub fn name(&self) -> String {
        match self {
            SseOp::Const(bits) => format!("x86_vconst(0x{bits:032x})"),
            SseOp::TwiceConst(bits) => format!("x86_vconst_twice(0x{bits:032x})"),
            SseOp::Twice => "x86_vinserti128_twice".into(),
            SseOp::Join => "x86_vinserti128".into(),
            SseOp::Broadcast(l) => format!("x86_vpbroadcast{}", l.suffix()),
            SseOp::LowHalf => "x86_vlow128".into(),
            SseOp::HighHalf => "x86_vextracti128".into(),
            SseOp::Padd(l) => format!("x86_padd{}", l.suffix()),
            SseOp::Psub(l) => format!("x86_psub{}", l.suffix()),
            SseOp::Extreme(which, l) => format!("x86_{}{}", which.name(), l.suffix()),
            SseOp::Pmulld => "x86_pmulld".into(),
            SseOp::Pmullw => "x86_pmullw".into(),
            SseOp::Pand => "x86_pand".into(),
            SseOp::Por => "x86_por".into(),
            SseOp::Pxor => "x86_pxor".into(),
            SseOp::Psadbw => "x86_psadbw".into(),
            SseOp::Pmaddwd => "x86_pmaddwd".into(),
            SseOp::Punpckl(l) => format!("x86_punpckl{}", unpack_suffix(*l)),
            SseOp::Punpckh(l) => format!("x86_punpckh{}", unpack_suffix(*l)),
            SseOp::Shufps(imm) => format!("x86_shufps(0x{imm:02x})"),
            SseOp::Pack(l) => format!("x86_pack{}", l.suffix()),
            SseOp::Pmuludq => "x86_pmuludq".into(),
            SseOp::Pcmpeq(l) => format!("x86_pcmpeq{}", l.suffix()),
            SseOp::Pcmpgt(l) => format!("x86_pcmpgt{}", l.suffix()),
            SseOp::Pandn => "x86_pandn".into(),
            SseOp::Float(op, l) => format!("x86_{}{}", op.name(), l.suffix()),
            SseOp::FloatCmp(cmp, l) => format!("x86_cmp{}{}", cmp.predicate().1, l.suffix()),
            SseOp::IntsToFloats(l) => format!("x86_cvtdq2{}", l.suffix()),
            SseOp::PsllI(l, n) => format!("x86_psll{}({n})", l.suffix()),
            SseOp::PsrlI(l, n) => format!("x86_psrl{}({n})", l.suffix()),
            SseOp::PsraI(l, n) => format!("x86_psra{}({n})", l.suffix()),
            SseOp::Pshufd(imm) => format!("x86_pshufd(0x{imm:02x})"),
            SseOp::FromGpr(l) => format!("x86_movd_to_xmm({:?})", l.lane_type()),
            SseOp::ToGpr(l) => format!("x86_movd_from_xmm({:?})", l.lane_type()),
        }
    }
}

/// `bw`, `wd`, `dq`, `qdq`: an unpack names the width it interleaves and the
/// width that results.
pub fn unpack_suffix(lanes: Lanes) -> &'static str {
    match lanes {
        Lanes::I8x16 => "bw",
        Lanes::I16x8 => "wd",
        Lanes::I32x4 => "dq",
        Lanes::I64x2 => "qdq",
    }
}

impl std::fmt::Display for VecOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VecOp::Const(bits) => write!(f, "vconst(0x{bits:032x})"),
            VecOp::Splat(l) => write!(f, "vsplat.{l:?}"),
            VecOp::Insert0(l) => write!(f, "vinsert0.{l:?}"),
            VecOp::Add(l) => write!(f, "vadd.{l:?}"),
            VecOp::Sub(l) => write!(f, "vsub.{l:?}"),
            VecOp::Mul(l) => write!(f, "vmul.{l:?}"),
            VecOp::And => write!(f, "vand"),
            VecOp::Or => write!(f, "vor"),
            VecOp::Xor => write!(f, "vxor"),
            VecOp::Shl(l, n) => write!(f, "vshl.{l:?}({n})"),
            VecOp::Shr(l, n) => write!(f, "vshr.{l:?}({n})"),
            VecOp::Sar(l, n) => write!(f, "vsar.{l:?}({n})"),
            VecOp::SumBytes => write!(f, "vsumbytes"),
            VecOp::SumWordPairs => write!(f, "vsumwordpairs"),
            VecOp::Evens(l) => write!(f, "vevens{}", l.suffix()),
            VecOp::Odds(l) => write!(f, "vodds{}", l.suffix()),
            VecOp::InterleaveLow(l) => write!(f, "vinterleavelo{}", l.suffix()),
            VecOp::InterleaveHigh(l) => write!(f, "vinterleavehi{}", l.suffix()),
            VecOp::Pack(l) => write!(f, "vpack.{l:?}"),
            VecOp::MulEvenU32 => write!(f, "vmulevenu32"),
            VecOp::Eq(l) => write!(f, "veq.{l:?}"),
            VecOp::Gt(l) => write!(f, "vgt.{l:?}"),
            VecOp::Extreme(which, l) => write!(f, "v{}.{l:?}", which.name()),
            VecOp::Twice => write!(f, "vtwice"),
            VecOp::Join => write!(f, "vjoin"),
            VecOp::LowHalf => write!(f, "vlow"),
            VecOp::HighHalf => write!(f, "vhigh"),
            VecOp::AndNot => write!(f, "vandnot"),
            VecOp::SplatFloat(l) => write!(f, "vsplat.{l:?}"),
            VecOp::Float(op, l) => write!(f, "v{}.{l:?}", op.name()),
            VecOp::FloatCmp(cmp, l) => write!(f, "v{}.{l:?}", cmp.predicate().1),
            VecOp::IntsToFloats(l) => write!(f, "vints_to_floats.{l:?}"),
            VecOp::Shuffle32(imm) => write!(f, "vshuffle32(0x{imm:02x})"),
            VecOp::Extract0(l) => write!(f, "vextract0.{l:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splat_and_iota_bits_put_lane_zero_low() {
        assert_eq!(Lanes::I32x4.splat_bits(-1), u128::MAX);
        assert_eq!(
            Lanes::I16x8.splat_bits(0x1_0005),
            0x0005_0005_0005_0005_0005_0005_0005_0005
        );
        assert_eq!(
            Lanes::I32x4.iota_bits(),
            0x0000_0003_0000_0002_0000_0001_0000_0000
        );
        assert_eq!(
            Lanes::I8x16.iota_bits(),
            0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100
        );
    }
}
