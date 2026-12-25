//! `__int128`, which gcc has beside the types of the standard, in two registers.
//!
//! The IR has no value of 128 bits. The one a [`Value`] of such a type stands for is a constant
//! that names a pair of halves in [`FnCtx::halves`], and nothing computes with it.

use blitzgen::ir::builder::Value;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType};

use super::{FnCtx, convention::Part};

/// The two registers such an integer is passed in.
pub(super) fn wide_parts() -> Vec<Part> {
    vec![Part::word(0), Part::word(8)]
}

impl FnCtx<'_> {
    /// The value whose halves, the low one first, are these.
    pub(super) fn wide(&mut self, halves: [Value; 2]) -> Value {
        // Each has a name of its own, so that no two with the same low half are mixed up.
        let name = self.builder.iconst(self.halves.len() as i64, Type::I64);
        self.halves.insert(name, halves);
        name
    }

    pub(super) fn halves_of(&self, value: Value) -> [Value; 2] {
        self.halves[&value]
    }

    fn word(&mut self, value: i64) -> Value {
        self.builder.iconst(value, Type::I64)
    }

    pub(super) fn wide_constant(&mut self, value: i128) -> Value {
        let halves = [value as i64, (value >> 64) as i64].map(|half| self.word(half));
        self.wide(halves)
    }

    pub(super) fn load_wide(&mut self, addr: Value) -> Value {
        let low = self.builder.load(addr, Type::I64);
        let above = self.at(addr, 8);
        let high = self.builder.load(above, Type::I64);
        self.wide([low, high])
    }

    pub(super) fn store_wide(&mut self, addr: Value, value: Value) {
        let [low, high] = self.halves_of(value);
        self.builder.store(addr, low);
        let above = self.at(addr, 8);
        self.builder.store(above, high);
    }

    /// A value that is zero exactly when `value` is, and its type.
    pub(super) fn truth_of(&mut self, value: Value, ty: &CType) -> (Value, CType) {
        if !ty.is_wide() {
            return (value, ty.clone());
        }
        let [low, high] = self.halves_of(value);
        (self.builder.or(low, high), CType::ULong)
    }

    /// Converts between two arithmetic or pointer types, at least one of which has 128 bits.
    pub(super) fn convert_wide(&mut self, value: Value, from: &CType, to: &CType) -> Value {
        let call = |ctx: &mut Self, name: &str, args: &[Value], returned: &[Type]| {
            ctx.builder.call(name, args, returned)
        };
        if from.is_wide() && to.is_wide() {
            return value;
        }
        if from.is_wide() {
            let halves = self.halves_of(value);
            if !to.is_float() {
                return self.emit_convert(halves[0], &CType::ULong, to);
            }
            let (name, ty) = match (from.is_signed(), to) {
                (true, CType::Float) => ("__floattisf", Type::F32),
                (true, _) => ("__floattidf", Type::F64),
                (false, CType::Float) => ("__floatuntisf", Type::F32),
                (false, _) => ("__floatuntidf", Type::F64),
            };
            return call(self, name, &halves, &[ty])[0];
        }
        if from.is_float() {
            let name = match (from, to.is_signed()) {
                (CType::Float, true) => "__fixsfti",
                (CType::Float, false) => "__fixunssfti",
                (_, true) => "__fixdfti",
                (_, false) => "__fixunsdfti",
            };
            let halves = call(self, name, &[value], &[Type::I64, Type::I64]);
            return self.wide([halves[0], halves[1]]);
        }
        let halves = self.widen(value, from);
        self.wide(halves)
    }

    pub(super) fn negate_wide(&mut self, value: Value) -> Value {
        let zero = self.word(0);
        let halves = self.halves_of(value);
        let negated = self.builder.sub_wide([zero, zero], halves);
        self.wide(negated)
    }

    pub(super) fn invert_wide(&mut self, value: Value) -> Value {
        let ones = self.word(-1);
        let inverted = self
            .halves_of(value)
            .map(|half| self.builder.xor(half, ones));
        self.wide(inverted)
    }

    /// `left op right` for two values of the type `ty`, and the type of the result.
    pub(super) fn wide_binop(
        &mut self,
        op: BinOp,
        left: Value,
        right: Value,
        ty: &CType,
    ) -> (Value, CType) {
        let (a, b) = (self.halves_of(left), self.halves_of(right));
        let result = match op {
            BinOp::Add => self.builder.add_wide(a, b),
            BinOp::Sub => self.builder.sub_wide(a, b),
            BinOp::Mul => {
                let [low, high] = self.builder.mul_wide(false, a[0], b[0]);
                let cross = [(a[0], b[1]), (a[1], b[0])];
                let high = cross.into_iter().fold(high, |high, (x, y)| {
                    let product = self.builder.mul(x, y);
                    self.builder.add(high, product)
                });
                [low, high]
            }
            BinOp::Div | BinOp::Mod => {
                let name = match (op, ty.is_signed()) {
                    (BinOp::Div, true) => "__divti3",
                    (BinOp::Div, false) => "__udivti3",
                    (_, true) => "__modti3",
                    (_, false) => "__umodti3",
                };
                let args = [a[0], a[1], b[0], b[1]];
                let halves = self.builder.call(name, &args, &[Type::I64, Type::I64]);
                [halves[0], halves[1]]
            }
            BinOp::BitAnd => [0, 1].map(|i| self.builder.and(a[i], b[i])),
            BinOp::BitOr => [0, 1].map(|i| self.builder.or(a[i], b[i])),
            BinOp::BitXor => [0, 1].map(|i| self.builder.xor(a[i], b[i])),
            BinOp::Shl | BinOp::Shr => unreachable!("a shift does not convert its count"),
            BinOp::And | BinOp::Or => unreachable!("these take truths"),
            _ => return (self.compare_wide(op, a, b, ty.is_signed()), CType::Int),
        };
        (self.wide(result), ty.clone())
    }

    /// 1 if the comparison `op` holds, and 0 if not.
    fn compare_wide(&mut self, op: BinOp, a: [Value; 2], b: [Value; 2], is_signed: bool) -> Value {
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            let [low, high] = [0, 1].map(|i| self.builder.xor(a[i], b[i]));
            let differs = self.builder.or(low, high);
            let zero = self.word(0);
            let cc = if matches!(op, BinOp::Eq) {
                CondCode::Eq
            } else {
                CondCode::Ne
            };
            return self.emit_icmp_val(cc, differs, zero);
        }
        // The low halves decide where the high ones are the same.
        let (low, high) = match (op, is_signed) {
            (BinOp::Lt, true) => (CondCode::Ult, CondCode::Slt),
            (BinOp::Lt, false) => (CondCode::Ult, CondCode::Ult),
            (BinOp::Le, true) => (CondCode::Ule, CondCode::Slt),
            (BinOp::Le, false) => (CondCode::Ule, CondCode::Ult),
            (BinOp::Gt, true) => (CondCode::Ugt, CondCode::Sgt),
            (BinOp::Gt, false) => (CondCode::Ugt, CondCode::Ugt),
            (BinOp::Ge, true) => (CondCode::Uge, CondCode::Sgt),
            (BinOp::Ge, false) => (CondCode::Uge, CondCode::Ugt),
            _ => unreachable!("{op:?} is not a comparison"),
        };
        let by_low = self.emit_icmp_val(low, a[0], b[0]);
        let by_high = self.emit_icmp_val(high, a[1], b[1]);
        let same = self.builder.icmp(CondCode::Eq, a[1], b[1]);
        self.builder.select(CondCode::Eq, same, by_low, by_high)
    }

    /// `value`, of type `ty`, shifted by `count`, an `I64` below 128.
    pub(super) fn shift_wide(
        &mut self,
        op: BinOp,
        value: Value,
        count: Value,
        ty: &CType,
    ) -> Value {
        let [low, high] = self.halves_of(value);
        let [last, one, word] = [63, 1, 64].map(|n| self.word(n));
        // A half is shifted by less than 64, and then once more where the count is not.
        let within = self.builder.and(count, last);
        let rest = self.builder.xor(within, last);
        let zero = self.word(0);
        let past = self.builder.and(count, word);
        let is_past = self.builder.icmp(CondCode::Ne, past, zero);
        let builder = &mut *self.builder;
        let halves = if matches!(op, BinOp::Shl) {
            let moved = builder.shl(low, within);
            let carried = builder.shr(low, one);
            let carried = builder.shr(carried, rest);
            let above = builder.shl(high, within);
            let above = builder.or(above, carried);
            [
                builder.select(CondCode::Ne, is_past, zero, moved),
                builder.select(CondCode::Ne, is_past, moved, above),
            ]
        } else {
            let (moved, filled) = if ty.is_signed() {
                (builder.sar(high, within), builder.sar(high, last))
            } else {
                (builder.shr(high, within), zero)
            };
            let carried = builder.shl(high, one);
            let carried = builder.shl(carried, rest);
            let below = builder.shr(low, within);
            let below = builder.or(below, carried);
            [
                builder.select(CondCode::Ne, is_past, moved, below),
                builder.select(CondCode::Ne, is_past, filled, moved),
            ]
        };
        self.wide(halves)
    }
}
