//! The type each op produces, and what it requires of its operands.

use std::fmt;

use super::{Arith, MachOp, Op, PseudoOp, PureOp};
use crate::ir::condcode::CondCode;
use crate::ir::types::Type;

/// The operand types of one node, checked against what its op takes.
///
/// Each check panics naming the op and every operand type.
struct Operands<'a> {
    op: &'a Op,
    types: &'a [Type],
}

impl<'a> Operands<'a> {
    #[track_caller]
    fn require(&self, holds: bool, what: fmt::Arguments) {
        assert!(holds, "{:?} {what}, got {:?}", self.op, self.types);
    }

    #[track_caller]
    fn count(&self, n: usize) {
        self.require(self.types.len() == n, format_args!("takes {n} operand(s)"));
    }

    /// `N` operands, whatever their types.
    #[track_caller]
    fn any<const N: usize>(&self) -> &'a [Type; N] {
        self.count(N);
        self.types.try_into().expect("the count was checked")
    }

    /// `N` operands of type `ty`.
    #[track_caller]
    fn all<const N: usize>(&self, ty: &Type) {
        let types = self.any::<N>();
        self.require(
            types.iter().all(|t| t == ty),
            format_args!("requires {ty:?} operands"),
        );
    }

    #[track_caller]
    fn integer(&self) -> &'a Type {
        let [t] = self.any();
        self.require(t.is_integer(), format_args!("requires an integer operand"));
        t
    }

    /// Two integers of one type, which is returned.
    #[track_caller]
    fn same_integers(&self) -> &'a Type {
        let [a, b] = self.any();
        self.require(
            a.is_integer() && a == b,
            format_args!("requires two integers of one type"),
        );
        a
    }

    /// A value and a shift amount or bit index, which may differ in width.
    /// Returns the value's type.
    #[track_caller]
    fn shifted(&self) -> &'a Type {
        let [value, by] = self.any();
        self.require(
            value.is_integer() && by.is_integer(),
            format_args!("requires an integer and an integer amount"),
        );
        value
    }

    #[track_caller]
    fn float(&self) -> &'a Type {
        let [t] = self.any();
        self.require(t.is_float(), format_args!("requires a float operand"));
        t
    }

    #[track_caller]
    fn same_floats(&self) -> &'a Type {
        let [a, b] = self.any();
        self.require(
            a.is_float() && a == b,
            format_args!("requires two floats of one type"),
        );
        a
    }

    /// Flags, then as many integers of one type, which is returned.
    #[track_caller]
    fn behind_flags(&self, integers: usize) -> &'a Type {
        self.count(integers + 1);
        let ty = &self.types[1];
        self.require(
            self.types[0] == Type::Flags
                && ty.is_integer()
                && self.types[1..].iter().all(|t| t == ty),
            format_args!("requires flags and integers of one type"),
        );
        ty
    }

    /// Flags, then two values of one type, which is returned.
    #[track_caller]
    fn choice(&self) -> &'a Type {
        let [flags, a, b] = self.any();
        self.require(
            *flags == Type::Flags && a == b,
            format_args!("requires flags and two values of one type"),
        );
        a
    }
}

fn with_flags(ty: &Type) -> Type {
    Type::Pair(Box::new(ty.clone()), Box::new(Type::Flags))
}

impl Op {
    /// Returns the type this node produces, given the types of its children.
    ///
    /// Panics on type mismatches or wrong child counts.
    pub fn result_type(&self, child_types: &[Type]) -> Type {
        let operands = Operands {
            op: self,
            types: child_types,
        };
        match self {
            Op::Pure(op) => pure(op, &operands),
            Op::Mach(op) => mach(op, &operands),
            Op::Pseudo(op) => pseudo(op, &operands),
        }
    }
}

fn pure(op: &PureOp, operands: &Operands) -> Type {
    match op {
        PureOp::Vec(v) => v.result_type(operands.types),
        PureOp::MulHi { .. } | PureOp::MulLow { .. } => {
            operands.all::<2>(&Type::I64);
            Type::I64
        }
        PureOp::BitScan(_) | PureOp::CountOnes | PureOp::ByteSwap => operands.integer().clone(),
        PureOp::ArithFlags(op) => {
            let ty = operands.same_integers();
            operands.require(
                *op != Arith::Mul || has_lea(ty),
                format_args!("multiplies I32 or I64"),
            );
            Type::Flags
        }
        PureOp::AddCarry | PureOp::SubBorrow => operands.behind_flags(2).clone(),
        PureOp::Lookup(table) => {
            operands.all::<2>(&Type::I64);
            table.ty.clone()
        }

        PureOp::Add
        | PureOp::Sub
        | PureOp::Mul
        | PureOp::UDiv
        | PureOp::SDiv
        | PureOp::URem
        | PureOp::SRem
        | PureOp::And
        | PureOp::Or
        | PureOp::Xor => operands.same_integers().clone(),
        PureOp::Shl | PureOp::Shr | PureOp::Sar | PureOp::Rotl => operands.shifted().clone(),
        PureOp::Icmp(_) => {
            operands.same_integers();
            Type::Flags
        }

        PureOp::Fadd | PureOp::Fsub | PureOp::Fmul | PureOp::Fdiv => operands.same_floats().clone(),
        PureOp::Fsqrt => operands.float().clone(),
        PureOp::Fcmp(_) => {
            operands.same_floats();
            Type::Flags
        }

        PureOp::Sext(to) | PureOp::Zext(to) | PureOp::Trunc(to) | PureOp::IntToFloat(to) => {
            operands.integer();
            to.clone()
        }
        PureOp::FloatToInt(to) => {
            operands.float();
            to.clone()
        }
        PureOp::FloatExt => {
            operands.all::<1>(&Type::F32);
            Type::F64
        }
        PureOp::FloatTrunc => {
            operands.all::<1>(&Type::F64);
            Type::F32
        }
        PureOp::Bitcast(to) => {
            operands.count(1);
            to.clone()
        }

        PureOp::Iconst(_, ty)
        | PureOp::Fconst(_, ty)
        | PureOp::Param(_, ty)
        | PureOp::BlockParam(_, _, ty) => {
            operands.count(0);
            ty.clone()
        }

        PureOp::Select(_) => operands.choice().clone(),
        PureOp::Proj0 | PureOp::Proj1 => {
            let [Type::Pair(first, second)] = operands.any() else {
                panic!("{op:?} requires a pair, got {:?}", operands.types);
            };
            if *op == PureOp::Proj0 {
                (**first).clone()
            } else {
                (**second).clone()
            }
        }
        PureOp::Addr { .. } => {
            operands.all::<2>(&Type::I64);
            Type::I64
        }
    }
}

#[expect(clippy::too_many_lines, reason = "an exhaustive table, one arm per op")]
fn mach(op: &MachOp, operands: &Operands) -> Type {
    match op {
        MachOp::X86Sse(sse) => {
            operands.count(sse.arity());
            sse.result_type(operands.types.first())
        }
        MachOp::X86Lookup(table) => {
            operands.all::<2>(&Type::I64);
            table.ty.clone()
        }

        MachOp::X86Add
        | MachOp::X86Sub
        | MachOp::X86And
        | MachOp::X86Or
        | MachOp::X86Xor
        | MachOp::X86Imul3
        | MachOp::X86ShldImm(_) => with_flags(operands.same_integers()),
        MachOp::X86Shl
        | MachOp::X86Sar
        | MachOp::X86Shr
        | MachOp::X86Rol
        | MachOp::X86Bts
        | MachOp::X86Btr
        | MachOp::X86Btc => with_flags(operands.shifted()),
        MachOp::X86AddI(_)
        | MachOp::X86SubI(_)
        | MachOp::X86ImulI(_)
        | MachOp::X86BitScan(_)
        | MachOp::X86AndI(_)
        | MachOp::X86OrI(_)
        | MachOp::X86XorI(_)
        | MachOp::X86ShlImm(_)
        | MachOp::X86ShrImm(_)
        | MachOp::X86SarImm(_)
        | MachOp::X86RolImm(_)
        | MachOp::X86BtsI(_)
        | MachOp::X86BtrI(_)
        | MachOp::X86BtcI(_)
        | MachOp::X86Neg => with_flags(operands.integer()),
        MachOp::X86Bits(op) => {
            let ty = match op.arity() {
                1 => operands.integer(),
                _ if op.is_shift() => operands.shifted(),
                _ => operands.same_integers(),
            };
            operands.require(has_lea(ty), format_args!("takes I32 or I64"));
            ty.clone()
        }
        MachOp::X86Bswap => {
            let ty = operands.integer();
            operands.require(has_lea(ty), format_args!("swaps I32 or I64"));
            ty.clone()
        }
        MachOp::X86Adc | MachOp::X86Sbb => with_flags(operands.behind_flags(2)),
        MachOp::X86AdcI(_) | MachOp::X86SbbI(_) => with_flags(operands.behind_flags(1)),
        MachOp::X86Test { ty } => {
            operands.all::<2>(ty);
            Type::Flags
        }
        MachOp::X86CmpI { .. } | MachOp::X86TestI { .. } => {
            operands.integer();
            Type::Flags
        }

        MachOp::X86Idiv(ty) | MachOp::X86Div(ty) => {
            operands.all::<2>(ty);
            operands.require(
                ty.is_integer() && *ty != Type::I8,
                format_args!("divides 16, 32 or 64 bits, since a byte's remainder is in AH"),
            );
            Type::Pair(Box::new(ty.clone()), Box::new(ty.clone()))
        }

        MachOp::X86MulWide { .. } => {
            operands.all::<2>(&Type::I64);
            Type::Pair(Box::new(Type::I64), Box::new(Type::I64))
        }

        MachOp::X86Lea2 | MachOp::X86Lea3 { .. } => {
            let ty = operands.same_integers();
            operands.require(has_lea(ty), format_args!("computes I32 or I64"));
            ty.clone()
        }
        // The index is `ClassId::NONE` when there is none, and then has no type.
        MachOp::X86Lea4 { .. } => {
            let [base, _] = operands.any();
            operands.require(has_lea(base), format_args!("computes I32 or I64"));
            base.clone()
        }

        MachOp::X86Cmov(cc) => {
            let ty = operands.choice();
            operands.require(
                ty.is_integer() && !matches!(cc, CondCode::OrdEq | CondCode::UnordNe),
                format_args!("moves integers on one flag test"),
            );
            ty.clone()
        }
        MachOp::X86Setcc(_) => {
            operands.all::<1>(&Type::Flags);
            Type::I8
        }
        MachOp::X86SbbSelf(ty) => {
            operands.all::<1>(&Type::Flags);
            ty.clone()
        }

        MachOp::X86Addsd | MachOp::X86Subsd | MachOp::X86Mulsd | MachOp::X86Divsd => {
            operands.all::<2>(&Type::F64);
            Type::F64
        }
        MachOp::X86Addss | MachOp::X86Subss | MachOp::X86Mulss | MachOp::X86Divss => {
            operands.all::<2>(&Type::F32);
            Type::F32
        }
        MachOp::X86Sqrtsd => {
            operands.all::<1>(&Type::F64);
            Type::F64
        }
        MachOp::X86Sqrtss => {
            operands.all::<1>(&Type::F32);
            Type::F32
        }
        MachOp::X86Ucomisd | MachOp::X86UcomisdCc(_) => {
            operands.all::<2>(&Type::F64);
            Type::Flags
        }
        MachOp::X86Ucomiss | MachOp::X86UcomissCc(_) => {
            operands.all::<2>(&Type::F32);
            Type::Flags
        }

        MachOp::X86Cvtsi2sd(from) => {
            operands.integer();
            operands.require(
                matches!(from, Type::I32 | Type::I64),
                format_args!("reads I32 or I64"),
            );
            Type::F64
        }
        MachOp::X86Cvtsi2ss(from) => {
            operands.integer();
            operands.require(
                matches!(from, Type::I32 | Type::I64),
                format_args!("reads I32 or I64"),
            );
            Type::F32
        }
        MachOp::X86Cvttsd2si(to) => {
            operands.all::<1>(&Type::F64);
            to.clone()
        }
        MachOp::X86Cvttss2si(to) => {
            operands.all::<1>(&Type::F32);
            to.clone()
        }
        MachOp::X86Cvtsd2ss => {
            operands.all::<1>(&Type::F64);
            Type::F32
        }
        MachOp::X86Cvtss2sd => {
            operands.all::<1>(&Type::F32);
            Type::F64
        }

        MachOp::X86Movsx { from, to }
        | MachOp::X86Movzx { from, to }
        | MachOp::X86Trunc { from, to }
        | MachOp::X86Bitcast { from, to } => {
            operands.all::<1>(from);
            to.clone()
        }
    }
}

fn has_lea(ty: &Type) -> bool {
    matches!(ty, Type::I32 | Type::I64)
}

fn pseudo(op: &PseudoOp, operands: &Operands) -> Type {
    match op {
        PseudoOp::LoadResult(_, ty)
        | PseudoOp::CallResult(_, ty, _)
        | PseudoOp::SecondResult(_, ty, _)
        | PseudoOp::SyncResult(_, _, ty) => {
            operands.count(0);
            ty.clone()
        }
        PseudoOp::StackAddr(_) | PseudoOp::GlobalAddr(..) | PseudoOp::ThreadLocalAddr(..) => {
            operands.count(0);
            Type::I64
        }
        PseudoOp::StoreBarrier
        | PseudoOp::SyncBarrier(_)
        | PseudoOp::VoidCallBarrier(..)
        | PseudoOp::TerminatorArgs(_)
        | PseudoOp::BranchCond => Type::I64,
        PseudoOp::SpillStore(_)
        | PseudoOp::SpillLoad(_)
        | PseudoOp::XmmSpillStore(_)
        | PseudoOp::XmmSpillLoad(_) => {
            unreachable!("{op:?} is made after the e-graph, which is what asks for types")
        }
    }
}
