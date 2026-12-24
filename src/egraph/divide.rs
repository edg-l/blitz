//! Division and remainder by a constant, without a division.
//!
//! A quotient `x / d` is `x * M >> s` for a multiplier `M` a little over `2^s / d`, where
//! `s` is large enough that the excess never reaches the next integer (Granlund and
//! Montgomery, "Division by Invariant Integers using Multiplication", 1994). How large
//! depends on how large `x` can be, which the e-graph often knows.
//!
//! Up to 32 bits the product mostly fits an `I64` multiply. Otherwise the quotient comes
//! from the high half of a 128-bit product ([`PureOp::MulHi`]).
//!
//! A remainder is `x - x / d * d`, over the quotient's own class, so a program that wants
//! both computes one quotient. A power of two needs shifts and masks alone.
//!
//! Each form joins the class of the division, and the cost model picks.

use smallvec::smallvec;

use crate::egraph::egraph::{EGraph, NodeSnap};
use crate::egraph::known_bits::type_mask;
use crate::egraph::rewrite::{Equivalents, NodeRule};
use crate::ir::condcode::CondCode;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

pub(crate) const RULES: &[(&str, NodeRule)] = &[("divide", divide)];

fn divide(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(op @ (PureOp::UDiv | PureOp::URem | PureOp::SDiv | PureOp::SRem)) = &snap.op
    else {
        return smallvec![];
    };
    let (x, divisor) = (snap.children[0], snap.children[1]);
    let Some((d, ty)) = egraph.get_constant(divisor) else {
        return smallvec![];
    };
    // The rules for `x / 1`, `x / -1` and their remainders are in `algebraic`. A division
    // by zero stays one.
    if matches!(d, -1..=1) && !(d == -1 && matches!(op, PureOp::UDiv | PureOp::URem)) {
        return smallvec![];
    }
    let max = egraph.upper_bound(x);
    let is_signed = matches!(op, PureOp::SDiv | PureOp::SRem);
    if is_signed && d > 0 && max <= type_mask(&ty) >> 1 {
        let unsigned = if *op == PureOp::SDiv {
            PureOp::UDiv
        } else {
            PureOp::URem
        };
        return smallvec![egraph.add_op(unsigned, &snap.children)];
    }
    let mut on = Quotient { egraph, x, ty };
    let form = match op {
        PureOp::UDiv => Some(on.unsigned(d as u64 & type_mask(&on.ty), max)),
        PureOp::SDiv => on.signed(d),
        PureOp::URem => {
            let d_bits = d as u64 & type_mask(&on.ty);
            if d_bits.is_power_of_two() {
                Some(on.masked(x, d_bits - 1))
            } else {
                Some(on.remainder(PureOp::UDiv, divisor))
            }
        }
        _ => match d.unsigned_abs() {
            size if size.is_power_of_two() => Some(on.signed_low_bits(size)),
            _ => Some(on.remainder(PureOp::SDiv, divisor)),
        },
    };
    form.into_iter().collect()
}

/// `x / d` for a caller that knows no `x` it is read for to be over `max`, where the type
/// alone does not say so. `d` is 2 or more.
pub(crate) fn quotient_up_to(egraph: &mut EGraph, x: ClassId, d: u64, max: u64) -> ClassId {
    let ty = egraph.class(x).ty.clone();
    Quotient { egraph, x, ty }.unsigned(d, max)
}

/// `x % d`, on the same terms.
pub(crate) fn remainder_up_to(egraph: &mut EGraph, x: ClassId, d: u64, max: u64) -> ClassId {
    let ty = egraph.class(x).ty.clone();
    let mut on = Quotient { egraph, x, ty };
    if d.is_power_of_two() {
        return on.masked(x, d - 1);
    }
    let quotient = on.unsigned(d, max);
    let divisor = on.constant(d, &on.ty.clone());
    on.less_multiple(quotient, divisor)
}

/// Builds the forms of a quotient of `x`.
struct Quotient<'a> {
    egraph: &'a mut EGraph,
    x: ClassId,
    ty: Type,
}

impl Quotient<'_> {
    fn op(&mut self, op: PureOp, children: &[ClassId]) -> ClassId {
        self.egraph.add_op(op, children)
    }

    /// A constant of type `ty`, whose bits are the low ones of `bits`.
    fn constant(&mut self, bits: u64, ty: &Type) -> ClassId {
        let unused = 64 - ty.bit_width();
        let value = ((bits << unused) as i64) >> unused;
        self.op(PureOp::Iconst(value, ty.clone()), &[])
    }

    /// `value`, of type `ty`, shifted by `by` bits.
    fn shifted(&mut self, shift: PureOp, value: ClassId, by: u32, ty: &Type) -> ClassId {
        if by == 0 {
            return value;
        }
        let by = self.constant(by.into(), ty);
        self.op(shift, &[value, by])
    }

    fn masked(&mut self, value: ClassId, mask: u64) -> ClassId {
        let mask = self.constant(mask, &self.ty.clone());
        self.op(PureOp::And, &[value, mask])
    }

    /// `x` as an `I64`.
    fn widened(&mut self, extend: fn(Type) -> PureOp) -> ClassId {
        if self.ty == Type::I64 {
            return self.x;
        }
        self.op(extend(Type::I64), &[self.x])
    }

    /// An `I64` as the type of the quotient.
    fn narrowed(&mut self, value: ClassId) -> ClassId {
        if self.ty == Type::I64 {
            return value;
        }
        self.op(PureOp::Trunc(self.ty.clone()), &[value])
    }

    /// `x` less the multiple of the divisor the quotient stands for.
    fn remainder(&mut self, quotient: PureOp, divisor: ClassId) -> ClassId {
        let quotient = self.op(quotient, &[self.x, divisor]);
        self.less_multiple(quotient, divisor)
    }

    /// `x - quotient * divisor`.
    fn less_multiple(&mut self, quotient: ClassId, divisor: ClassId) -> ClassId {
        let multiple = self.op(PureOp::Mul, &[quotient, divisor]);
        self.op(PureOp::Sub, &[self.x, multiple])
    }

    /// `x / d` where no `x` is over `max`.
    fn unsigned(&mut self, d: u64, max: u64) -> ClassId {
        let ty = self.ty.clone();
        if max < d {
            return self.constant(0, &ty);
        }
        if d.is_power_of_two() {
            return self.shifted(PureOp::Shr, self.x, d.trailing_zeros(), &ty);
        }
        if max - d < d {
            // It fits once or not at all.
            let divisor = self.constant(d, &ty);
            let [one, zero] = [1, 0].map(|v| self.constant(v, &ty));
            let flags = self.op(PureOp::Icmp(CondCode::Uge), &[self.x, divisor]);
            return self.op(PureOp::Select(CondCode::Uge), &[flags, one, zero]);
        }
        let quotient = match UnsignedPlan::new(d, max) {
            UnsignedPlan::Low { by, shift } => {
                let x = self.widened(PureOp::Zext);
                let by = self.constant(by, &Type::I64);
                let product = self.op(PureOp::Mul, &[x, by]);
                self.shifted(PureOp::Shr, product, shift, &Type::I64)
            }
            UnsignedPlan::High { first, by, shift } => {
                let x = self.widened(PureOp::Zext);
                let x = self.shifted(PureOp::Shr, x, first, &Type::I64);
                let high = self.high(false, x, by);
                self.shifted(PureOp::Shr, high, shift, &Type::I64)
            }
            UnsignedPlan::HighAndOne { by, shift } => {
                let x = self.widened(PureOp::Zext);
                let high = self.high(false, x, by);
                // `(x + high) / 2`, whose sum could carry out of 64 bits.
                let rest = self.op(PureOp::Sub, &[x, high]);
                let half = self.shifted(PureOp::Shr, rest, 1, &Type::I64);
                let mean = self.op(PureOp::Add, &[half, high]);
                self.shifted(PureOp::Shr, mean, shift, &Type::I64)
            }
        };
        self.narrowed(quotient)
    }

    /// The high half of `x * by`.
    fn high(&mut self, signed: bool, x: ClassId, by: u64) -> ClassId {
        let by = self.constant(by, &Type::I64);
        self.op(PureOp::MulHi { signed }, &[x, by])
    }

    /// `x / d` rounded toward zero, or `None` for the one divisor whose magnitude the type
    /// does not hold.
    fn signed(&mut self, d: i64) -> Option<ClassId> {
        let ty = self.ty.clone();
        let width = ty.bit_width();
        let size = d.unsigned_abs();
        if size == 1 << (width - 1) {
            return None;
        }
        if size.is_power_of_two() {
            let biased = self.biased(size);
            let quotient = self.shifted(PureOp::Sar, biased, size.trailing_zeros(), &ty);
            if d > 0 {
                return Some(quotient);
            }
            let zero = self.constant(0, &ty);
            return Some(self.op(PureOp::Sub, &[zero, quotient]));
        }
        let (by, shift) = signed_multiplier(size, width);
        let x = self.widened(PureOp::Sext);
        let floor = if shift < 64 {
            let by = self.constant(by, &Type::I64);
            let product = self.op(PureOp::Mul, &[x, by]);
            self.shifted(PureOp::Sar, product, shift, &Type::I64)
        } else {
            // Read as signed, a multiplier with its top bit set is `2^64` too small.
            let mut high = self.high(true, x, by);
            if by >> 63 == 1 {
                high = self.op(PureOp::Add, &[high, x]);
            }
            self.shifted(PureOp::Sar, high, shift - 64, &Type::I64)
        };
        let floor = self.narrowed(floor);
        // One below the quotient where `x` is negative.
        let sign = self.shifted(PureOp::Sar, self.x, width - 1, &ty);
        Some(self.op(
            PureOp::Sub,
            &if d > 0 { [floor, sign] } else { [sign, floor] },
        ))
    }

    /// `x`, with `size - 1` added where it is negative, so that a shift rounds it toward
    /// zero. `size` is a power of two.
    fn biased(&mut self, size: u64) -> ClassId {
        let bias = self.bias(size);
        self.op(PureOp::Add, &[self.x, bias])
    }

    /// `size - 1` where `x` is negative and 0 elsewhere.
    fn bias(&mut self, size: u64) -> ClassId {
        let ty = self.ty.clone();
        let width = ty.bit_width();
        let bits = size.trailing_zeros();
        // The sign bit alone is the bias of 2.
        let sign = if bits == 1 {
            self.x
        } else {
            self.shifted(PureOp::Sar, self.x, width - 1, &ty)
        };
        self.shifted(PureOp::Shr, sign, width - bits, &ty)
    }

    /// `x % size` with the sign of `x`, for `size` a power of two.
    fn signed_low_bits(&mut self, size: u64) -> ClassId {
        let bias = self.bias(size);
        let biased = self.op(PureOp::Add, &[self.x, bias]);
        let low = self.masked(biased, size - 1);
        self.op(PureOp::Sub, &[low, bias])
    }
}

/// How to divide by a constant that is no power of two.
#[derive(Debug, PartialEq, Eq)]
enum UnsignedPlan {
    /// `x * by >> shift`, whose product fits 64 bits.
    Low { by: u64, shift: u32 },
    /// The high half of `(x >> first) * by`, shifted.
    High { first: u32, by: u64, shift: u32 },
    /// The high half of `x * (2^64 + by)`, shifted by one more than `shift`.
    HighAndOne { by: u64, shift: u32 },
}

impl UnsignedPlan {
    /// The plan for every `x` up to `max`, which is at least `2 * d`.
    fn new(d: u64, max: u64) -> Self {
        let wide = u128::from;
        // `x * by / 2^shift` is over `x / d` by `x * excess / (d * 2^shift)`, which has to
        // stay under `1 / d`.
        let multiplier = |d: u64, max: u64, shift: u32| {
            let by = (1u128 << shift).div_ceil(wide(d));
            let excess = by * wide(d) - (1 << shift);
            (excess * wide(max) < 1 << shift).then_some(by)
        };
        let smallest = |d, max, shifts: std::ops::Range<u32>| {
            let mut exact = shifts.filter_map(|s| Some((multiplier(d, max, s)?, s)));
            exact.next()
        };
        if let Some((by, shift)) = smallest(d, max, 0..64)
            && by * wide(max) < 1 << 64
        {
            let by = by as u64;
            return UnsignedPlan::Low { by, shift };
        }
        let high = |first: u32| {
            let (by, shift) = smallest(d >> first, max >> first, 64..128)?;
            Some(UnsignedPlan::High {
                first,
                by: u64::try_from(by).ok()?,
                shift: shift - 64,
            })
        };
        high(0)
            .or_else(|| high(d.trailing_zeros()))
            .unwrap_or_else(|| {
                // The excess is below `d`, and `2^(shift - 64)` is not.
                let shift = 64 + d.ilog2() + 1;
                let by = (1u128 << shift).div_ceil(wide(d));
                UnsignedPlan::HighAndOne {
                    by: by as u64,
                    shift: shift - 65,
                }
            })
    }
}

/// `(by, shift)` such that `x * by >> shift`, rounded down, is `x / size` rounded toward
/// zero for every signed `x` of `width` bits that is not negative, and one less for every
/// one that is. `size` is no power of two. The shift is 64 or more where the type is as wide as a register.
fn signed_multiplier(size: u64, width: u32) -> (u64, u32) {
    let size = u128::from(size);
    let largest = 1u128 << (width - 1);
    let shifts = if width == 64 { 64..127 } else { 0..64 };
    let mut exact = shifts.filter_map(|shift| {
        // Over the true ratio even where that is an integer, so a negative multiple of
        // the divisor lands below its quotient as well.
        let by = (1u128 << shift) / size + 1;
        let excess = by * size - (1 << shift);
        (excess * largest < 1 << shift).then_some((by, shift))
    });
    let (by, shift) = exact.next().expect("some shift under 2 * width is exact");
    let by = u64::try_from(by).expect("the smallest multiplier has `width` bits");
    (by, shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values around every power of two, around multiples of `d`, and some between.
    fn samples(d: u64) -> Vec<u64> {
        let edges = (0..64).flat_map(|b| [(1u64 << b) - 1, 1 << b, (1 << b) + 1]);
        let multiples = (0..40).flat_map(|i| {
            let q = (u64::MAX / d) >> i;
            let m = q * d;
            [m.wrapping_sub(1), m, m.wrapping_add(1)]
        });
        let spread = (0..200u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let ends = [0, u64::MAX, u64::MAX - 1];
        let all = edges.chain(multiples).chain(spread).chain(ends);
        all.flat_map(|x| [x, x.wrapping_neg()]).collect()
    }

    fn divisors(width: u32) -> impl Iterator<Item = u64> {
        let mask = u64::MAX >> (64 - width);
        let powers = (1..width).flat_map(|b| [(1u64 << b) - 1, 1 << b, (1 << b) + 1]);
        let more = [
            mask,
            mask - 1,
            641,
            1000,
            1_000_000_007,
            0x9e37_79b9_7f4a_7c15,
            mask / 2,
            mask / 3,
        ];
        let all = (2..400).chain(powers).chain(more);
        all.map(move |d| d & mask).filter(|&d| d > 1)
    }

    fn apply(plan: &UnsignedPlan, x: u64) -> u64 {
        let high = |x: u64, by: u64| ((u128::from(x) * u128::from(by)) >> 64) as u64;
        match *plan {
            UnsignedPlan::Low { by, shift } => {
                x.checked_mul(by).expect("the product fits") >> shift
            }
            UnsignedPlan::High { first, by, shift } => high(x >> first, by) >> shift,
            UnsignedPlan::HighAndOne { by, shift } => {
                let high = high(x, by);
                ((x - high) / 2 + high) >> shift
            }
        }
    }

    #[test]
    fn unsigned_plans_are_exact() {
        for width in [8, 16, 32, 64] {
            for spare in [0, 1, 5] {
                let max = (u64::MAX >> (64 - width)) >> spare;
                for d in divisors(width).filter(|d| !d.is_power_of_two() && *d <= max / 2) {
                    let plan = UnsignedPlan::new(d, max);
                    for x in samples(d).into_iter().map(|x| x & max) {
                        assert_eq!(apply(&plan, x), x / d, "{x} / {d} under {max}: {plan:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn signed_multipliers_are_exact() {
        for width in [8, 16, 32, 64] {
            let unused = 64 - width;
            let shifts_do = |d: &u64| d.is_power_of_two();
            for d in divisors(width).filter(|d| d >> (width - 1) == 0 && !shifts_do(d)) {
                let (by, shift) = signed_multiplier(d, width);
                for x in samples(d) {
                    let x = ((x << unused) as i64) >> unused;
                    let product = i128::from(x) * i128::from(by);
                    if shift < 64 {
                        i64::try_from(product).expect("the product fits");
                    }
                    let quotient = (product >> shift) as i64 + i64::from(x < 0);
                    assert_eq!(quotient, x / d as i64, "{x} / {d} in {width} bits");
                }
            }
        }
    }

    #[test]
    fn every_byte_by_every_byte() {
        for d in (3..=255u64).filter(|d| !d.is_power_of_two()) {
            let max = 255.max(2 * d);
            let plan = UnsignedPlan::new(d, max);
            assert!((0..=max).all(|x| apply(&plan, x) == x / d), "{d}");
        }
        for d in (3..128u64).filter(|d| !d.is_power_of_two()) {
            let (by, shift) = signed_multiplier(d, 8);
            let quotient = |x: i64| ((x * by as i64) >> shift) + i64::from(x < 0);
            assert!((-128..128).all(|x| quotient(x) == x / d as i64), "{d}");
        }
    }

    fn equal_form(op: PureOp, ty: &Type, d: i64) -> bool {
        let mut g = EGraph::with_rules();
        let x = g.add_op(PureOp::Param(0, ty.clone()), &[]);
        let d = g.add_op(PureOp::Iconst(d, ty.clone()), &[]);
        let quotient = g.add_op(op.clone(), &[x, d]);
        g.rebuild();
        let class = g.class(g.unionfind.find_immutable(quotient));
        let is_other = |n: &Op| match n {
            Op::Pure(p) => !matches!(p, PureOp::Proj0 | PureOp::Proj1) && *p != op,
            _ => false,
        };
        class.nodes.iter().any(|n| is_other(&n.op))
    }

    #[test]
    fn every_operation_and_width_has_another_form() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            for op in [PureOp::UDiv, PureOp::URem, PureOp::SDiv, PureOp::SRem] {
                for d in [2, 7, 16, 100, -3, -8] {
                    assert!(equal_form(op.clone(), &ty, d), "{op:?} {ty:?} by {d}");
                }
            }
        }
    }

    #[test]
    fn zero_and_the_least_value_stay_divisions() {
        for op in [PureOp::UDiv, PureOp::URem, PureOp::SDiv, PureOp::SRem] {
            assert!(!equal_form(op, &Type::I32, 0));
        }
        assert!(!equal_form(PureOp::SDiv, &Type::I32, i32::MIN.into()));
    }
}
