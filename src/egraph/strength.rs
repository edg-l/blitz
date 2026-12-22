use crate::egraph::egraph::{EGraph, NodeSnap};
use crate::egraph::rewrite::{Equivalents, NodeRule};
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

pub(crate) const RULES: &[(&str, NodeRule)] = &[("strength_reduce", strength_reduce)];

/// Multiplication, division and remainder by a constant as shifts, masks and
/// adds: `Mul(a, 2^n)`, `Mul(a, 3/5/9)` and [`decompose_const_mul`]'s forms,
/// `UDiv(a, 2^n)`, `URem(a, 2^n)`, and an `I64` `SDiv(a, 2^n)` rounded toward
/// zero.
fn strength_reduce(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let class_id = snap.class_id;
    let children = &snap.children;
    let mut equal = Equivalents::new();
    match &snap.op {
        Op::Pure(PureOp::Mul) if children.len() == 2 => {
            let a = children[0];
            let b = children[1];
            // Check both orderings for the constant
            let (val_opt, non_const) = if let Some((v, _ty)) = egraph.get_constant(b) {
                (Some(v), a)
            } else if let Some((v, _ty)) = egraph.get_constant(a) {
                (Some(v), b)
            } else {
                (None, a)
            };

            let Some(val) = val_opt else {
                return equal;
            };

            // Mul(a, 2^n) = Shl(a, n)
            if val > 0 && val.count_ones() == 1 {
                let n = val.trailing_zeros() as i64;
                let ty = egraph
                    .class(egraph.unionfind.find_immutable(class_id))
                    .ty
                    .clone();
                let n_class = egraph.add_op(PureOp::Iconst(n, ty), &[]);
                let shl = egraph.add_op(PureOp::Shl, &[non_const, n_class]);
                equal.push(shl);
            }

            if let Some(alt) = decompose_const_mul(egraph, class_id, non_const, val) {
                equal.push(alt);
            }

            // Mul(a, 3/5/9) = Add(a, Shl(a, 1/2/3))
            let shift_for_mul: Option<i64> = match val {
                3 => Some(1),
                5 => Some(2),
                9 => Some(3),
                _ => None,
            };
            if let Some(n) = shift_for_mul {
                let ty = egraph
                    .class(egraph.unionfind.find_immutable(class_id))
                    .ty
                    .clone();
                let n_class = egraph.add_op(PureOp::Iconst(n, ty), &[]);
                let shl = egraph.add_op(PureOp::Shl, &[non_const, n_class]);
                let sum = egraph.add_op(PureOp::Add, &[non_const, shl]);
                equal.push(sum);
            }
        }

        Op::Pure(PureOp::UDiv) if children.len() == 2 => {
            let a = children[0];
            let b = children[1];
            let Some((val, _ty)) = egraph.get_constant(b) else {
                return equal;
            };
            // UDiv(a, 2^n) = Shr(a, n)
            if val > 0 && val.count_ones() == 1 {
                let n = val.trailing_zeros() as i64;
                let ty = egraph
                    .class(egraph.unionfind.find_immutable(class_id))
                    .ty
                    .clone();
                let n_class = egraph.add_op(PureOp::Iconst(n, ty), &[]);
                let shr = egraph.add_op(PureOp::Shr, &[a, n_class]);
                equal.push(shr);
            }
        }

        Op::Pure(PureOp::URem) if children.len() == 2 => {
            let a = children[0];
            let b = children[1];
            let Some((val, _ty)) = egraph.get_constant(b) else {
                return equal;
            };
            // URem(a, 2^n) = And(a, 2^n - 1)
            if val > 0 && val.count_ones() == 1 {
                let mask = val.wrapping_sub(1);
                let ty = egraph
                    .class(egraph.unionfind.find_immutable(class_id))
                    .ty
                    .clone();
                let mask_class = egraph.add_op(PureOp::Iconst(mask, ty), &[]);
                let and = egraph.add_op(PureOp::And, &[a, mask_class]);
                equal.push(and);
            }
        }

        Op::Pure(PureOp::SDiv) if children.len() == 2 => {
            let a = children[0];
            let b = children[1];
            let Some((val, ty)) = egraph.get_constant(b) else {
                return equal;
            };
            // SDiv(a, 2^n) for I64: Sar(Add(a, Shr(Sar(a, 63), 64-n)), n)
            // val == 1 would produce Shr(_, 64) which is UB on x86-64 (shift masked to 63).
            if ty == Type::I64 && val > 1 && val.count_ones() == 1 {
                let n = val.trailing_zeros() as i64;
                let c63 = egraph.add_op(PureOp::Iconst(63, Type::I64), &[]);
                let c64_minus_n = egraph.add_op(PureOp::Iconst(64 - n, Type::I64), &[]);
                let cn = egraph.add_op(PureOp::Iconst(n, Type::I64), &[]);
                // Sar(a, 63)
                let sar63 = egraph.add_op(PureOp::Sar, &[a, c63]);
                // Shr(Sar(a, 63), 64-n)
                let shr_adj = egraph.add_op(PureOp::Shr, &[sar63, c64_minus_n]);
                // Add(a, Shr(...))
                let adj_add = egraph.add_op(PureOp::Add, &[a, shr_adj]);
                // Sar(Add(...), n)
                let result = egraph.add_op(PureOp::Sar, &[adj_add, cn]);
                equal.push(result);
            }
        }

        _ => {}
    }
    equal
}

/// A shift-and-add form of `x * k`, or `None` where there is no short one.
///
/// This is the one rule in the set whose result is not unambiguously better:
/// `imul` is a single instruction, and the decomposition is two, so which wins
/// is a question about their relative cost rather than about the shape of the
/// expression. It is added as an alternative and extraction decides, which is
/// what an e-graph is for. Every other rule here would be sound to apply
/// destructively.
///
/// Three forms, all of them two instructions:
///
/// - `k = m << n` for `m` in 3, 5, 9 -- `(x * m) << n`, where the inner
///   multiply is the `lea` form the rule below produces. `x * 12` is
///   `lea (x + x*2)` then `shl 2`, which is what gcc emits.
/// - `k = 2^n - 1` -- `(x << n) - x`.
/// - `k = 2^n + 1` -- `(x << n) + x`.
///
/// Deliberately not covered: an arbitrary two-bit `k` as `(x << a) + (x << b)`.
/// That is three instructions against `imul`'s one, and at this cost model it
/// loses, so adding it would widen every such class to no purpose. The bound on
/// this rule is that it fires only on a constant multiplier and emits a fixed
/// shape, so no chain of it can compound -- unlike reassociation, whose
/// associations of an n-term chain are Catalan-many.
fn decompose_const_mul(
    egraph: &mut EGraph,
    class_id: ClassId,
    x: ClassId,
    k: i64,
) -> Option<ClassId> {
    let ty = egraph
        .class(egraph.unionfind.find_immutable(class_id))
        .ty
        .clone();
    if !ty.is_integer() {
        return None;
    }
    let width = i64::from(ty.bit_width());
    if k <= 0 {
        return None;
    }

    // A shift by the type's own width or more is undefined, and a decomposition
    // is only worth having while it stays shorter than the multiply.
    let shift_ok = |n: i64| n > 0 && n < width;

    let shl = |egraph: &mut EGraph, val: ClassId, n: i64| {
        let n_class = egraph.add_op(PureOp::Iconst(n, ty.clone()), &[]);
        egraph.add_op(PureOp::Shl, &[val, n_class])
    };

    // k = m << n, m in {3,5,9}: the inner multiply becomes a `lea` on its own.
    let n = k.trailing_zeros() as i64;
    let odd = k >> n;
    if shift_ok(n) && matches!(odd, 3 | 5 | 9) {
        let m = egraph.add_op(PureOp::Iconst(odd, ty.clone()), &[]);
        let inner = egraph.add_op(PureOp::Mul, &[x, m]);
        return Some(shl(egraph, inner, n));
    }

    // k = 2^n - 1, and k = 2^n + 1 beyond the 3/5/9 the `lea` rule already has.
    for (delta, op) in [(1, PureOp::Sub), (-1, PureOp::Add)] {
        let Some(pow) = k.checked_add(delta) else {
            continue;
        };
        if pow > 0 && pow.count_ones() == 1 {
            let n = pow.trailing_zeros() as i64;
            if shift_ok(n) {
                let shifted = shl(egraph, x, n);
                return Some(egraph.add_op(op, &[shifted, x]));
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {

    use super::*;

    fn iconst(g: &mut EGraph, v: i64, ty: Type) -> ClassId {
        g.add_op(PureOp::Iconst(v, ty), &[])
    }

    // Mul(a, 8) => Shl(a, 3)
    #[test]
    fn mul_pow2_becomes_shl() {
        let mut g = EGraph::with_rules();
        let a = g.add_op(PureOp::Iconst(99, Type::I64), &[]);
        let eight = iconst(&mut g, 8, Type::I64);
        let mul = g.add_op(PureOp::Mul, &[a, eight]);
        g.rebuild();

        // Shl(a, 3) should be in same class as mul
        let three = iconst(&mut g, 3, Type::I64);
        let shl = g.add_op(PureOp::Shl, &[a, three]);
        assert_eq!(g.find(mul), g.find(shl));
    }

    // UDiv(a, 4) => Shr(a, 2)
    #[test]
    fn udiv_pow2_becomes_shr() {
        let mut g = EGraph::with_rules();
        let a = g.add_op(PureOp::Iconst(100, Type::I64), &[]);
        let four = iconst(&mut g, 4, Type::I64);
        let udiv = g.add_op(PureOp::UDiv, &[a, four]);
        g.rebuild();

        let two = iconst(&mut g, 2, Type::I64);
        let shr = g.add_op(PureOp::Shr, &[a, two]);
        assert_eq!(g.find(udiv), g.find(shr));
    }

    // URem(a, 8) => And(a, 7)
    #[test]
    fn urem_pow2_becomes_and() {
        let mut g = EGraph::with_rules();
        let a = g.add_op(PureOp::Iconst(200, Type::I64), &[]);
        let eight = iconst(&mut g, 8, Type::I64);
        let urem = g.add_op(PureOp::URem, &[a, eight]);
        g.rebuild();

        let seven = iconst(&mut g, 7, Type::I64);
        let and = g.add_op(PureOp::And, &[a, seven]);
        assert_eq!(g.find(urem), g.find(and));
    }

    // Mul(a, 3) => Add(a, Shl(a, 1))
    #[test]
    fn mul_by_3_lea_form() {
        let mut g = EGraph::with_rules();
        let a = g.add_op(PureOp::Iconst(7, Type::I64), &[]);
        let three = iconst(&mut g, 3, Type::I64);
        let mul = g.add_op(PureOp::Mul, &[a, three]);
        g.rebuild();

        let one = iconst(&mut g, 1, Type::I64);
        let shl1 = g.add_op(PureOp::Shl, &[a, one]);
        let sum = g.add_op(PureOp::Add, &[a, shl1]);
        assert_eq!(g.find(mul), g.find(sum));
    }

    // SDiv(a, 4, I64) produces the signed div pattern
    #[test]
    fn sdiv_pow2_signed_pattern() {
        let mut g = EGraph::with_rules();
        let a = g.add_op(PureOp::Iconst(1, Type::I64), &[]);
        let four = iconst(&mut g, 4, Type::I64);
        let sdiv = g.add_op(PureOp::SDiv, &[a, four]);
        g.rebuild();

        // Just verify the sdiv class gained nodes (it merged with the pattern)
        let canon = g.find(sdiv);
        let class = g.class(canon);
        assert!(
            class.nodes.len() > 1,
            "SDiv class should have the pattern as an equivalent"
        );
    }
}
