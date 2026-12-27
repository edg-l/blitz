use smallvec::smallvec;

use crate::egraph::egraph::{EGraph, NodeSnap};
use crate::egraph::enode::ENode;
use crate::egraph::known_bits::type_mask;
use crate::egraph::rewrite::{Equivalents, NodeRule};
use crate::ir::condcode::CondCode;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

// ── Helpers ───────────────────────────────────────────────────────────────────

fn make_iconst(egraph: &mut EGraph, val: i64, ty: Type) -> ClassId {
    egraph.add_op(PureOp::Iconst(val, ty), &[])
}

/// Mask a constant value to the type's bit width and sign-extend from the top bit,
/// so that i64 representation stays consistent with the narrower type.
/// For 64-bit types (or non-integer types), returns `val` unchanged.
pub(crate) fn mask_to_type(val: i64, ty: &Type) -> i64 {
    if !ty.is_integer() {
        return val;
    }
    let width = ty.bit_width();
    if width >= 64 {
        return val;
    }
    let mask = (1i64 << width) - 1;
    let masked = val & mask;
    // Sign-extend from the top bit of the narrower type.
    let sign_bit = 1i64 << (width - 1);
    if masked & sign_bit != 0 {
        masked | !mask
    } else {
        masked
    }
}

// ── Entry point ───────────────────────────────────────────────────────────────

/// Every algebraic rule, in the order a round runs them. Each sees the same
/// snapshot, so a node a rule adds is first read by the next round.
pub(crate) const RULES: &[(&str, NodeRule)] = &[
    ("identity", identity),
    ("annihilation", annihilation),
    ("idempotence", idempotence),
    ("inverse", inverse),
    ("cancellation", cancellation),
    ("double_negation", double_negation),
    ("constant_folding", constant_folding),
    ("float_constant_conversion", float_constant_conversion),
    ("float_constant_negation", float_constant_negation),
    ("bitcast_folding", bitcast_folding),
    ("commutativity", commutativity),
    ("reassociation", reassociation),
    ("shift_combining", shift_combining),
    ("absorption", absorption),
    ("div_identity", div_identity),
    ("select_same_arms", select_same_arms),
    ("comparison_select_folding", comparison_select_folding),
    (
        "select_of_materialized_condition",
        select_of_materialized_condition,
    ),
    ("extension_folding", extension_folding),
    ("complement", complement),
    ("demorgan", demorgan),
    ("negation_distribution", negation_distribution),
    ("select_of_zero_test", select_of_zero_test),
];

/// The type of `class`'s value.
fn class_type(egraph: &EGraph, class: ClassId) -> Type {
    egraph
        .class(egraph.unionfind.find_immutable(class))
        .ty
        .clone()
}

/// The nodes of `class`, copied out so the rule can add to the graph while
/// walking them.
fn class_nodes(egraph: &EGraph, class: ClassId) -> Vec<ENode> {
    egraph
        .class(egraph.unionfind.find_immutable(class))
        .nodes
        .clone()
}

fn is_constant(egraph: &EGraph, class: ClassId, value: i64) -> bool {
    egraph.get_constant(class).is_some_and(|(v, _)| v == value)
}

/// The comparison that holds exactly when `cc` does of `flags`, where `cc` is
/// `Eq` or `Ne` and `flags` compare a difference or a sum with zero:
/// `a - b == 0` is `a == b`, and `a + k == 0` is `a == -k` for a constant `k`.
///
/// Both hold in wrapping arithmetic, `k` the type's least value included.
///
/// **This is not an equality of flags.** The two comparisons agree on the zero
/// flag alone: when `a - b` overflows, its sign and whether `a < b` differ. One
/// flags class serves every condition tested on the same operands, so merging
/// the two would answer `a - b < 0` with `a < b`. Whoever reads the flags is
/// rewritten instead, since the condition it tests is stated there.
pub(crate) fn zero_test(egraph: &mut EGraph, flags: ClassId, cc: CondCode) -> Option<ClassId> {
    if !matches!(cc, CondCode::Eq | CondCode::Ne) {
        return None;
    }
    let tested = class_nodes(egraph, flags).into_iter().find_map(|node| {
        if !matches!(node.op, Op::Pure(PureOp::Icmp(_))) {
            return None;
        }
        let (lhs, rhs) = (node.children[0], node.children[1]);
        if is_constant(egraph, rhs, 0) {
            Some(lhs)
        } else {
            is_constant(egraph, lhs, 0).then_some(rhs)
        }
    })?;
    let (a, b) = class_nodes(egraph, tested).into_iter().find_map(|node| {
        let (x, y) = match node.children[..] {
            [x, y] => (x, y),
            _ => return None,
        };
        match node.op {
            Op::Pure(PureOp::Sub) => Some((x, y)),
            Op::Pure(PureOp::Add) => {
                let (var, k) = match (egraph.get_constant(x), egraph.get_constant(y)) {
                    (Some(k), None) => (y, k),
                    (None, Some(k)) => (x, k),
                    _ => return None,
                };
                let negated = mask_to_type(k.0.wrapping_neg(), &k.1);
                Some((var, make_iconst(egraph, negated, k.1)))
            }
            _ => None,
        }
    })?;
    // `0 - b` tested against zero would give `0 == b` back for ever.
    if is_constant(egraph, a, 0) || is_constant(egraph, b, 0) {
        return None;
    }
    Some(egraph.add_op(PureOp::Icmp(cc), &[a, b]))
}

/// `Select(Eq/Ne, flags, t, f)` on the comparison [`zero_test`] finds.
fn select_of_zero_test(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Select(cc)) = snap.op else {
        return smallvec![];
    };
    let Some(flags) = zero_test(egraph, snap.children[0], cc) else {
        return smallvec![];
    };
    smallvec![egraph.add(ENode {
        op: Op::Pure(PureOp::Select(cc)),
        children: smallvec![flags, snap.children[1], snap.children[2]],
    })]
}

// ── Identity rules ────────────────────────────────────────────────────────────

/// `Add/Or/Xor(a, 0) = a`, `Mul(a, 1) = a`, `And(a, -1) = a`, in either operand order, and
/// `Shl/Shr/Sar(a, 0) = a`.
fn identity(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let is_shift = matches!(snap.op, Op::Pure(PureOp::Shl | PureOp::Shr | PureOp::Sar));
    let neutral = match &snap.op {
        Op::Pure(PureOp::Add | PureOp::Or | PureOp::Xor) => 0,
        _ if is_shift => 0,
        Op::Pure(PureOp::Mul) => 1,
        Op::Pure(PureOp::And) => -1,
        _ => return smallvec![],
    };
    if snap.children.len() != 2 {
        return smallvec![];
    }
    let [lhs, rhs] = [snap.children[0], snap.children[1]];
    let mut equal = Equivalents::new();
    if is_constant(egraph, rhs, neutral) {
        equal.push(lhs);
    }
    if !is_shift && is_constant(egraph, lhs, neutral) {
        equal.push(rhs);
    }
    equal
}

// ── Annihilation rules ────────────────────────────────────────────────────────

/// `Mul(a, 0) = 0`, `And(a, 0) = 0`, `Or(a, -1) = -1`, in either operand order.
fn annihilation(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let absorbing = match &snap.op {
        Op::Pure(PureOp::Mul | PureOp::And) => 0,
        Op::Pure(PureOp::Or) => -1,
        _ => return smallvec![],
    };
    if snap.children.len() != 2 {
        return smallvec![];
    }
    let ty = [snap.children[1], snap.children[0]]
        .into_iter()
        .find_map(|c| egraph.get_constant(c).filter(|(v, _)| *v == absorbing))
        .map(|(_, ty)| ty);
    match ty {
        Some(ty) => smallvec![make_iconst(egraph, absorbing, ty)],
        None => smallvec![],
    }
}

// ── Idempotence rules ─────────────────────────────────────────────────────────

/// `And(a, a) = a`, `Or(a, a) = a`.
fn idempotence(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if !matches!(snap.op, Op::Pure(PureOp::And | PureOp::Or)) || snap.children.len() != 2 {
        return smallvec![];
    }
    let lhs = egraph.unionfind.find_immutable(snap.children[0]);
    let rhs = egraph.unionfind.find_immutable(snap.children[1]);
    if lhs == rhs {
        smallvec![lhs]
    } else {
        smallvec![]
    }
}

// ── Inverse rules ─────────────────────────────────────────────────────────────

/// `Sub(a, a) = 0`, `Xor(a, a) = 0`.
fn inverse(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if !matches!(snap.op, Op::Pure(PureOp::Sub | PureOp::Xor)) || snap.children.len() != 2 {
        return smallvec![];
    }
    if egraph.unionfind.find_immutable(snap.children[0])
        != egraph.unionfind.find_immutable(snap.children[1])
    {
        return smallvec![];
    }
    let ty = class_type(egraph, snap.class_id);
    smallvec![make_iconst(egraph, 0, ty)]
}

// ── Cancellation ──────────────────────────────────────────────────────────────

/// `(a + b) - a = b`, `a - (a + b) = 0 - b` and `(a + b) - (a + c) = b - c`.
fn cancellation(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::Sub) || snap.children.len() != 2 {
        return smallvec![];
    }
    // What a side is with one of its terms taken out: the term and the rest. A side that is
    // the term itself leaves nothing.
    let parts = |egraph: &EGraph, side: ClassId| {
        let side = egraph.unionfind.find_immutable(side);
        let mut parts = vec![(side, None)];
        for node in class_nodes(egraph, side) {
            if node.op == Op::Pure(PureOp::Add) && node.children.len() == 2 {
                let [a, b] = [0, 1].map(|i| egraph.unionfind.find_immutable(node.children[i]));
                parts.extend([(a, Some(b)), (b, Some(a))]);
            }
        }
        parts
    };
    let (left, right) = (
        parts(egraph, snap.children[0]),
        parts(egraph, snap.children[1]),
    );
    let mut equal = Equivalents::new();
    for &(term, kept) in &left {
        for &(_, taken) in right.iter().filter(|(other, _)| *other == term) {
            match (kept, taken) {
                (Some(kept), None) => equal.push(kept),
                (None, Some(taken)) => {
                    let ty = class_type(egraph, snap.class_id);
                    let zero = make_iconst(egraph, 0, ty);
                    equal.push(egraph.add_op(PureOp::Sub, &[zero, taken]));
                }
                (Some(kept), Some(taken)) => {
                    equal.push(egraph.add_op(PureOp::Sub, &[kept, taken]));
                }
                // `inverse` has this one.
                (None, None) => {}
            }
        }
    }
    equal
}

// ── Double negation ───────────────────────────────────────────────────────────

/// `Sub(0, Sub(0, a)) = a`.
fn double_negation(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::Sub)
        || snap.children.len() != 2
        || !is_constant(egraph, snap.children[0], 0)
    {
        return smallvec![];
    }
    class_nodes(egraph, snap.children[1])
        .into_iter()
        .filter(|inner| {
            inner.op == Op::Pure(PureOp::Sub)
                && inner.children.len() == 2
                && is_constant(egraph, inner.children[0], 0)
        })
        .map(|inner| inner.children[1])
        .collect()
}

// ── Constant folding ──────────────────────────────────────────────────────────

/// A constant float converted to the other width is a constant of that width, rounded to
/// nearest as the conversion at run time rounds it. A NaN is left to the instruction.
fn float_constant_conversion(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if !matches!(
        snap.op,
        Op::Pure(PureOp::FloatTrunc) | Op::Pure(PureOp::FloatExt)
    ) {
        return smallvec![];
    }
    let from = egraph.unionfind.find_immutable(snap.children[0]);
    let constant = egraph.class(from).nodes.iter().find_map(|n| match &n.op {
        Op::Pure(PureOp::Fconst(bits, Type::F64)) => {
            let x = f64::from_bits(*bits);
            let narrow = u64::from((x as f32).to_bits());
            (!x.is_nan()).then_some(PureOp::Fconst(narrow, Type::F32))
        }
        Op::Pure(PureOp::Fconst(bits, Type::F32)) => {
            let x = f32::from_bits(*bits as u32);
            let wide = f64::from(x).to_bits();
            (!x.is_nan()).then_some(PureOp::Fconst(wide, Type::F64))
        }
        _ => None,
    });
    match constant {
        Some(k) => smallvec![egraph.add_op(k, &[])],
        None => smallvec![],
    }
}

fn constant_folding(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let &[a, b] = snap.children.as_slice() else {
        return smallvec![];
    };
    let (Some((a, ty)), Some((b, _))) = (egraph.get_constant(a), egraph.get_constant(b)) else {
        return smallvec![];
    };
    match fold_constants(&snap.op, a, b, &ty) {
        Some(folded) => smallvec![make_iconst(egraph, folded, ty)],
        None => smallvec![],
    }
}

/// `a op b` for two constants of type `ty`, or `None` where the result is undefined or `op`
/// is no integer operation of two operands.
pub(crate) fn fold_constants(op: &Op, a: i64, b: i64, ty: &Type) -> Option<i64> {
    let Op::Pure(op) = op else {
        return None;
    };
    // A constant is held sign-extended from its width, so an I32 `0xfffffff9`
    // arrives as `-7`. An unsigned operation is over the value's own width and
    // must not see the sign bits above it: as a `u64`, `0xfffffff9u / 2` is
    // `0x7ffffffffffffffc`, whose low half is `0xfffffffc` where C has
    // `0x7ffffffc`. The signed operations are right on the extended value.
    let unsigned = |v: i64| v as u64 & type_mask(ty);
    let result = match op {
        PureOp::Add => a.wrapping_add(b),
        PureOp::Sub => a.wrapping_sub(b),
        PureOp::Mul => a.wrapping_mul(b),
        PureOp::UDiv if b != 0 => (unsigned(a) / unsigned(b)) as i64,
        PureOp::SDiv if b != 0 => a.wrapping_div(b),
        PureOp::URem if b != 0 => (unsigned(a) % unsigned(b)) as i64,
        PureOp::SRem if b != 0 => a.wrapping_rem(b),
        PureOp::And => a & b,
        PureOp::Or => a | b,
        PureOp::Xor => a ^ b,
        PureOp::Shl if (0..64).contains(&b) => a.wrapping_shl(b as u32),
        PureOp::Shr if (0..64).contains(&b) => (unsigned(a) >> b) as i64,
        PureOp::Sar if (0..64).contains(&b) => a.wrapping_shr(b as u32),
        _ => return None,
    };
    Some(mask_to_type(result, ty))
}

// ── Commutativity rules ───────────────────────────────────────────────────────

/// `Add(a,b) = Add(b,a)`, and the same for `Mul`, `And`, `Or`, `Xor`.
///
/// The swapped form is added only when the left child's canonical id is the
/// larger, so each pair gains at most one node and a chain of commutative ops
/// cannot grow combinatorially: a chain of 10+ `Add`s stays well under 50k
/// classes.
fn commutativity(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let commutative = matches!(
        &snap.op,
        Op::Pure(PureOp::Add | PureOp::Mul | PureOp::And | PureOp::Or | PureOp::Xor)
    );
    if !commutative || snap.children.len() != 2 {
        return smallvec![];
    }
    let a = egraph.unionfind.find_immutable(snap.children[0]);
    let b = egraph.unionfind.find_immutable(snap.children[1]);
    if a.0 <= b.0 {
        return smallvec![];
    }
    smallvec![egraph.add_op(snap.op.clone(), &[b, a])]
}

// ── Reassociation rules ───────────────────────────────────────────────────────

/// `Add(Add(a, b), c) = Add(a, Add(b, c))`, and the same for `Mul`, `And`, `Or` and `Xor`,
/// when `b` and `c` are constants and `a` is not.
///
/// That targets `(a + 3) + 5 -> a + 8` where `a` is a non-constant expression.
/// If all three are constants, constant folding already handles it, and
/// allowing reassociation on all-constant chains (e.g., 20 chained adds of
/// constants) causes combinatorial blowup via interaction with commutativity.
fn reassociation(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let associates = matches!(
        snap.op,
        Op::Pure(PureOp::Add | PureOp::Mul | PureOp::And | PureOp::Or | PureOp::Xor)
    );
    if !associates || snap.children.len() != 2 {
        return smallvec![];
    }
    let outer_lhs = snap.children[0];
    let c = snap.children[1];
    let outer_ty = class_type(egraph, snap.class_id);
    if !outer_ty.is_integer() {
        return smallvec![];
    }

    let mut equal = Equivalents::new();
    for inner in class_nodes(egraph, outer_lhs) {
        if inner.op != snap.op || inner.children.len() != 2 {
            continue;
        }
        let a = inner.children[0];
        let b = inner.children[1];

        // All operands must share the same integer type.
        if class_type(egraph, a) != outer_ty
            || class_type(egraph, b) != outer_ty
            || class_type(egraph, c) != outer_ty
        {
            continue;
        }
        if egraph.get_constant(a).is_some()
            || egraph.get_constant(b).is_none()
            || egraph.get_constant(c).is_none()
        {
            continue;
        }

        let bc = egraph.add_op(snap.op.clone(), &[b, c]);
        equal.push(egraph.add_op(snap.op.clone(), &[a, bc]));
    }
    equal
}

// ── Shift combining rules ─────────────────────────────────────────────────────

/// `Shl(Shl(a, n), m) = Shl(a, n+m)` when `n, m >= 0` and `n + m` is below the
/// type's width; the same for `Shr` and `Sar`.
fn shift_combining(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let is_shift = matches!(snap.op, Op::Pure(PureOp::Shl | PureOp::Shr | PureOp::Sar));
    if !is_shift || snap.children.len() != 2 {
        return smallvec![];
    }
    let Some((m, _)) = egraph.get_constant(snap.children[1]) else {
        return smallvec![];
    };
    if m < 0 {
        return smallvec![];
    }

    let mut equal = Equivalents::new();
    for inner in class_nodes(egraph, snap.children[0]) {
        if inner.op != snap.op || inner.children.len() != 2 {
            continue;
        }
        let a = inner.children[0];
        let Some((n, n_ty)) = egraph.get_constant(inner.children[1]) else {
            continue;
        };
        if n < 0 {
            continue;
        }
        let combined = n + m;
        // Guard against exceeding the type's bit width (not just 64).
        let class_ty = class_type(egraph, snap.class_id);
        let max_shift = if class_ty.is_integer() {
            (class_ty.bit_width() as i64) - 1
        } else {
            63
        };
        if combined > max_shift {
            continue;
        }

        let combined_const = make_iconst(egraph, combined, n_ty);
        equal.push(egraph.add_op(snap.op.clone(), &[a, combined_const]));
    }
    equal
}

// ── Absorption rules ──────────────────────────────────────────────────────────

/// `And(a, Or(a, c)) = a` and `Or(a, And(a, c)) = a`, in either operand order of
/// the outer op and either position of `a` in the inner one.
fn absorption(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let inner_op = match snap.op {
        Op::Pure(PureOp::And) => Op::Pure(PureOp::Or),
        Op::Pure(PureOp::Or) => Op::Pure(PureOp::And),
        _ => return smallvec![],
    };
    if snap.children.len() != 2 {
        return smallvec![];
    }
    let children = [snap.children[0], snap.children[1]];

    let mut equal = Equivalents::new();
    for (a, b) in [(children[0], children[1]), (children[1], children[0])] {
        let a_canon = egraph.unionfind.find_immutable(a);
        let absorbs = class_nodes(egraph, b).iter().any(|inner| {
            inner.op == inner_op
                && inner.children.len() == 2
                && inner
                    .children
                    .iter()
                    .any(|&x| egraph.unionfind.find_immutable(x) == a_canon)
        });
        if absorbs {
            equal.push(a);
        }
    }
    equal
}

// ── Division/remainder identity rules ─────────────────────────────────────────

/// `SDiv(a, 1) = a`, `UDiv(a, 1) = a`, `SRem(a, 1) = 0`, `URem(a, 1) = 0`,
/// `SDiv(a, -1) = Sub(0, a)`.
fn div_identity(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.children.len() != 2 {
        return smallvec![];
    }
    let a = snap.children[0];
    let b = snap.children[1];

    match &snap.op {
        Op::Pure(PureOp::SDiv | PureOp::UDiv) if is_constant(egraph, b, 1) => smallvec![a],
        Op::Pure(PureOp::SDiv) if is_constant(egraph, b, -1) => {
            let ty = class_type(egraph, snap.class_id);
            let zero = make_iconst(egraph, 0, ty);
            smallvec![egraph.add_op(PureOp::Sub, &[zero, a])]
        }
        Op::Pure(PureOp::SRem | PureOp::URem) if is_constant(egraph, b, 1) => {
            let ty = class_type(egraph, snap.class_id);
            smallvec![make_iconst(egraph, 0, ty)]
        }
        _ => smallvec![],
    }
}

// ── Select simplification rules ──────────────────────────────────────────────

/// `Select(c, a, a) = a`.
fn select_same_arms(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if !matches!(snap.op, Op::Pure(PureOp::Select(_))) || snap.children.len() != 3 {
        return smallvec![];
    }
    let t = snap.children[1];
    let f = snap.children[2];
    if egraph.unionfind.find_immutable(t) == egraph.unionfind.find_immutable(f) {
        smallvec![t]
    } else {
        smallvec![]
    }
}

// ── Materialized conditions ──────────────────────────────────────────────────

/// The flags and condition a test of `cond` under `cc` really decides, when
/// that test only reads back a condition: `cond` compares a `select` of two
/// constants, one zero and one not, against zero (or is such a select itself,
/// which a branch on a bare integer tests with `Ne`).
///
/// The select's arms say which way round the value encodes its condition, and
/// `cc` says which way round the test reads the value. The test holds when the
/// value is nonzero under `Ne` and zero under `Eq`; the value is nonzero exactly
/// when the select's condition holds if its true arm is the nonzero one. So the
/// answer is the select's condition or its negation. Arms that are both zero or
/// both nonzero make the test constant, which is not this function's to decide.
pub(crate) fn tested_condition(
    egraph: &EGraph,
    cond: ClassId,
    cc: CondCode,
) -> Option<(ClassId, CondCode)> {
    let holds_when_nonzero = match cc {
        CondCode::Ne => true,
        CondCode::Eq => false,
        _ => return None,
    };
    let is_zero = |c: ClassId| egraph.get_constant(c).is_some_and(|(v, _)| v == 0);
    let canon = egraph.unionfind.find_immutable(cond);
    let class = egraph.class(canon);
    let value = if class.ty == Type::Flags {
        class.nodes.iter().find_map(|node| match node.op {
            Op::Pure(PureOp::Icmp(_)) if is_zero(node.children[1]) => Some(node.children[0]),
            Op::Pure(PureOp::Icmp(_)) if is_zero(node.children[0]) => Some(node.children[1]),
            _ => None,
        })?
    } else if class.ty.is_integer() {
        cond
    } else {
        return None;
    };
    let canon = egraph.unionfind.find_immutable(value);
    egraph.class(canon).nodes.iter().find_map(|node| {
        let Op::Pure(PureOp::Select(sel_cc)) = node.op else {
            return None;
        };
        let t = egraph.get_constant(node.children[1])?.0;
        let f = egraph.get_constant(node.children[2])?.0;
        if (t != 0) == (f != 0) {
            return None;
        }
        let cc = if (t != 0) == holds_when_nonzero {
            sel_cc
        } else {
            sel_cc.negated()
        };
        Some((node.children[0], cc))
    })
}

/// `Select(cc, test, a, b)` where `test` only reads back a condition is
/// `Select(cc', flags, a, b)` on that condition's own flags: `(x < y) != 0 ? a
/// : b` is `x < y ? a : b`. See [`tested_condition`].
fn select_of_materialized_condition(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Select(cc)) = snap.op else {
        return smallvec![];
    };
    if snap.children.len() != 3 {
        return smallvec![];
    }
    let Some((flags, cc)) = tested_condition(egraph, snap.children[0], cc) else {
        return smallvec![];
    };
    smallvec![egraph.add(ENode {
        op: Op::Pure(PureOp::Select(cc)),
        children: smallvec![flags, snap.children[1], snap.children[2]],
    })]
}

// ── Comparison-select folding ────────────────────────────────────────────────
// Select(Icmp(cc, a, a), t, f) where cc is always-true  -> t
// Select(Icmp(cc, a, a), t, f) where cc is always-false -> f
// Select(Icmp(cc, c1, c2), t, f) where c1,c2 are constants -> t or f

pub(crate) fn eval_icmp(cc: &CondCode, a: i64, b: i64) -> Option<bool> {
    match cc {
        CondCode::Eq => Some(a == b),
        CondCode::Ne => Some(a != b),
        CondCode::Slt => Some(a < b),
        CondCode::Sle => Some(a <= b),
        CondCode::Sgt => Some(a > b),
        CondCode::Sge => Some(a >= b),
        CondCode::Ult => Some((a as u64) < (b as u64)),
        CondCode::Ule => Some((a as u64) <= (b as u64)),
        CondCode::Ugt => Some((a as u64) > (b as u64)),
        CondCode::Uge => Some((a as u64) >= (b as u64)),
        // Not conditions on how two integers compare.
        CondCode::Parity
        | CondCode::NotParity
        | CondCode::Overflow
        | CondCode::NoOverflow
        | CondCode::OrdEq
        | CondCode::UnordNe => None,
    }
}

fn comparison_select_folding(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Select(cc)) = snap.op else {
        return smallvec![];
    };
    if snap.children.len() != 3 {
        return smallvec![];
    }
    let t = snap.children[1];
    let f = snap.children[2];

    for icmp_node in class_nodes(egraph, snap.children[0]) {
        // Only the operands are read off the node. The condition is the
        // *select's*, because every `Icmp` over one pair of operands shares
        // a class -- `a == b` and `a != b` set the same flags -- so the cc
        // found here would be whichever node happened to be first.
        if !matches!(icmp_node.op, Op::Pure(PureOp::Icmp(_))) || icmp_node.children.len() != 2 {
            continue;
        }

        let a_canon = egraph.unionfind.find_immutable(icmp_node.children[0]);
        let b_canon = egraph.unionfind.find_immutable(icmp_node.children[1]);

        // Pattern A: same-operand comparison
        let target = if a_canon == b_canon {
            let always_true = matches!(
                cc,
                CondCode::Eq | CondCode::Sle | CondCode::Sge | CondCode::Ule | CondCode::Uge
            );
            let always_false = matches!(
                cc,
                CondCode::Ne | CondCode::Slt | CondCode::Sgt | CondCode::Ult | CondCode::Ugt
            );
            if always_true {
                Some(t)
            } else if always_false {
                Some(f)
            } else {
                None
            }
        } else {
            // Pattern B: constant-constant comparison
            let a_const = egraph.get_constant(icmp_node.children[0]);
            let b_const = egraph.get_constant(icmp_node.children[1]);
            if let (Some((val_a, _)), Some((val_b, _))) = (a_const, b_const) {
                match eval_icmp(&cc, val_a, val_b) {
                    Some(true) => Some(t),
                    Some(false) => Some(f),
                    None => None,
                }
            } else {
                None
            }
        };

        if let Some(target) = target {
            return smallvec![target];
        }
    }
    smallvec![]
}

// ── Extension folding rules ──────────────────────────────────────────────────

/// Two extensions of one kind compose into one, from the innermost type to the
/// outermost: `Sext(Sext(a))`, `Zext(Zext(a))`, `Trunc(Trunc(a))`.
fn extension_folding(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.children.len() != 1 {
        return smallvec![];
    }
    if !matches!(
        &snap.op,
        Op::Pure(PureOp::Sext(_) | PureOp::Zext(_) | PureOp::Trunc(_))
    ) {
        return smallvec![];
    }

    let mut equal = Equivalents::new();
    for inner in class_nodes(egraph, snap.children[0]) {
        if inner.children.len() != 1 {
            continue;
        }
        let same_kind = matches!(
            (&snap.op, &inner.op),
            (Op::Pure(PureOp::Sext(_)), Op::Pure(PureOp::Sext(_)))
                | (Op::Pure(PureOp::Zext(_)), Op::Pure(PureOp::Zext(_)))
                | (Op::Pure(PureOp::Trunc(_)), Op::Pure(PureOp::Trunc(_)))
        );
        if !same_kind {
            continue;
        }
        // The outer op already names the outer type: it is the fold, over `a`.
        equal.push(egraph.add_op(snap.op.clone(), &[inner.children[0]]));
    }
    equal
}

/// `-0.0 - c` is `c` with the other sign, whichever way the processor rounds. A NaN is left to the instruction.
fn float_constant_negation(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if !matches!(snap.op, Op::Pure(PureOp::Fsub)) {
        return smallvec![];
    }
    let constant = |class| {
        let class = egraph.unionfind.find_immutable(class);
        (egraph.class(class).nodes.iter()).find_map(|n| match &n.op {
            Op::Pure(PureOp::Fconst(bits, ty)) => Some((*bits, ty.clone())),
            _ => None,
        })
    };
    let (Some((zero, _)), Some((bits, ty))) =
        (constant(snap.children[0]), constant(snap.children[1]))
    else {
        return smallvec![];
    };
    let (sign, is_nan) = match ty {
        Type::F32 => (1 << 31, f32::from_bits(bits as u32).is_nan()),
        _ => (1 << 63, f64::from_bits(bits).is_nan()),
    };
    if zero != sign || is_nan {
        return smallvec![];
    }
    smallvec![egraph.add_op(PureOp::Fconst(bits ^ sign, ty), &[])]
}

/// The bits of a constant are a constant, and `Bitcast(Bitcast(a))` has the bits of `a`.
fn bitcast_folding(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Bitcast(to)) = &snap.op else {
        return smallvec![];
    };
    let mut equal = Equivalents::new();
    for inner in class_nodes(egraph, snap.children[0]) {
        match inner.op {
            Op::Pure(PureOp::Fconst(bits, _)) if to.is_integer() => {
                let value = mask_to_type(bits as i64, to);
                equal.push(make_iconst(egraph, value, to.clone()));
            }
            Op::Pure(PureOp::Iconst(value, from)) if to.is_float() => {
                let bits = value as u64 & type_mask(&from);
                equal.push(egraph.add_op(PureOp::Fconst(bits, to.clone()), &[]));
            }
            Op::Pure(PureOp::Bitcast(_)) => {
                let a = egraph.unionfind.find_immutable(inner.children[0]);
                equal.push(if egraph.class(a).ty == *to {
                    a
                } else {
                    egraph.add_op(snap.op.clone(), &[a])
                });
            }
            _ => {}
        }
    }
    equal
}

// ── Bitwise complement rules ─────────────────────────────────────────────────

/// `Or(a, Not(a)) = -1`, `And(a, Not(a)) = 0`, where `Not(x)` is `Xor(x, -1)`;
/// either operand order of both ops.
fn complement(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let result_val = match snap.op {
        Op::Pure(PureOp::Or) => -1i64,
        Op::Pure(PureOp::And) => 0i64,
        _ => return smallvec![],
    };
    if snap.children.len() != 2 {
        return smallvec![];
    }
    let children = [snap.children[0], snap.children[1]];

    let mut equal = Equivalents::new();
    for (a, b) in [(children[0], children[1]), (children[1], children[0])] {
        let a_canon = egraph.unionfind.find_immutable(a);
        let is_not_a = class_nodes(egraph, b).iter().any(|b_node| {
            if b_node.op != Op::Pure(PureOp::Xor) || b_node.children.len() != 2 {
                return false;
            }
            let x0 = egraph.unionfind.find_immutable(b_node.children[0]);
            let x1 = egraph.unionfind.find_immutable(b_node.children[1]);
            (x0 == a_canon && is_constant(egraph, b_node.children[1], -1))
                || (x1 == a_canon && is_constant(egraph, b_node.children[0], -1))
        });
        if is_not_a {
            let ty = class_type(egraph, snap.class_id);
            equal.push(make_iconst(egraph, result_val, ty));
        }
    }
    equal
}

// ── De Morgan's law rules ────────────────────────────────────────────────────

/// `Not(And(a,b)) = Or(Not(a), Not(b))` and `Not(Or(a,b)) = And(Not(a), Not(b))`,
/// where `Not(x)` is `Xor(x, -1)`.
fn demorgan(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::Xor) || snap.children.len() != 2 {
        return smallvec![];
    }
    let c0 = snap.children[0];
    let c1 = snap.children[1];
    let (inner, neg_child) = if is_constant(egraph, c1, -1) {
        (c0, c1)
    } else if is_constant(egraph, c0, -1) {
        (c1, c0)
    } else {
        return smallvec![];
    };

    let mut equal = Equivalents::new();
    for inner_node in class_nodes(egraph, inner) {
        if inner_node.children.len() != 2 {
            continue;
        }
        let target_op = match &inner_node.op {
            Op::Pure(PureOp::And) => Op::Pure(PureOp::Or),
            Op::Pure(PureOp::Or) => Op::Pure(PureOp::And),
            _ => continue,
        };
        let not_a = egraph.add_op(PureOp::Xor, &[inner_node.children[0], neg_child]);
        let not_b = egraph.add_op(PureOp::Xor, &[inner_node.children[1], neg_child]);
        equal.push(egraph.add_op(target_op, &[not_a, not_b]));
    }
    equal
}

// ── Negation distribution rule ───────────────────────────────────────────────

/// `Sub(0, Add(a, b)) = Add(Sub(0, a), Sub(0, b))`.
fn negation_distribution(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::Sub)
        || snap.children.len() != 2
        || !is_constant(egraph, snap.children[0], 0)
    {
        return smallvec![];
    }
    let zero = snap.children[0];

    let mut equal = Equivalents::new();
    for inner in class_nodes(egraph, snap.children[1]) {
        if inner.op != Op::Pure(PureOp::Add) || inner.children.len() != 2 {
            continue;
        }
        let neg_a = egraph.add_op(PureOp::Sub, &[zero, inner.children[0]]);
        let neg_b = egraph.add_op(PureOp::Sub, &[zero, inner.children[1]]);
        equal.push(egraph.add_op(PureOp::Add, &[neg_a, neg_b]));
    }
    equal
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;
    use crate::egraph::enode::ENode;

    fn iconst(g: &mut EGraph, v: i64, ty: Type) -> ClassId {
        g.add_op(PureOp::Iconst(v, ty), &[])
    }

    fn add(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add_op(PureOp::Add, &[a, b])
    }

    fn mul(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add_op(PureOp::Mul, &[a, b])
    }

    fn xor(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add_op(PureOp::Xor, &[a, b])
    }

    // Add(x, 0) merges with x
    #[test]
    fn add_identity_zero() {
        let mut g = EGraph::with_rules();
        let x = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let result = add(&mut g, x, zero);
        g.rebuild();
        assert_eq!(g.find(result), g.find(x));
    }

    #[test]
    fn a_shift_by_zero_is_its_operand_and_a_shifted_zero_is_not_the_count() {
        for op in [PureOp::Shl, PureOp::Shr, PureOp::Sar] {
            let mut g = EGraph::with_rules();
            let param = |g: &mut EGraph, n| {
                g.add(ENode {
                    op: Op::Pure(PureOp::Param(n, Type::I64)),
                    children: smallvec![],
                })
            };
            let (x, count) = (param(&mut g, 0), param(&mut g, 1));
            let zero = iconst(&mut g, 0, Type::I64);
            let by_zero = g.add_op(op.clone(), &[x, zero]);
            let of_zero = g.add_op(op, &[zero, count]);
            g.rebuild();
            assert_eq!(g.find(by_zero), g.find(x));
            assert_ne!(g.find(of_zero), g.find(count));
        }
    }

    // Mul(x, 0) merges with Iconst(0)
    #[test]
    fn mul_annihilation_zero() {
        let mut g = EGraph::with_rules();
        let x = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let result = mul(&mut g, x, zero);
        g.rebuild();
        assert_eq!(g.find(result), g.find(zero));
    }

    // Xor(x, x) merges with Iconst(0)
    #[test]
    fn xor_inverse() {
        let mut g = EGraph::with_rules();
        let x = iconst(&mut g, 42, Type::I64);
        let result = xor(&mut g, x, x);
        g.rebuild();
        let zero = iconst(&mut g, 0, Type::I64);
        assert_eq!(g.find(result), g.find(zero));
    }

    // constant fold Add(Iconst(3), Iconst(7)) => Iconst(10)
    #[test]
    fn constant_fold_add() {
        let mut g = EGraph::with_rules();
        let c3 = iconst(&mut g, 3, Type::I64);
        let c7 = iconst(&mut g, 7, Type::I64);
        let result = add(&mut g, c3, c7);
        g.rebuild();
        let ten = iconst(&mut g, 10, Type::I64);
        assert_eq!(g.find(result), g.find(ten));
    }

    /// Unsigned division, remainder and logical shift of narrow constants are
    /// over the type's width, not over the sign-extended spelling.
    #[test]
    fn constant_fold_unsigned_ops_at_width() {
        let cases = [
            (
                PureOp::UDiv,
                Type::I32,
                0xFFFF_FFF9u32 as i32 as i64,
                2,
                0x7FFF_FFFC,
            ),
            (
                PureOp::URem,
                Type::I32,
                0xFFFF_FFF9u32 as i32 as i64,
                10,
                4_294_967_289 % 10,
            ),
            (PureOp::Shr, Type::I32, -1, 28, 15),
            (PureOp::UDiv, Type::I16, 0xFFF0u16 as i16 as i64, 16, 0x0FFF),
            (PureOp::URem, Type::I8, 0xFFu8 as i8 as i64, 7, 255 % 7),
        ];
        for (op, ty, lhs, rhs, want) in cases {
            let mut g = EGraph::with_rules();
            let l = iconst(&mut g, lhs, ty.clone());
            let r = iconst(&mut g, rhs, ty.clone());
            let result = g.add_op(op.clone(), &[l, r]);
            g.rebuild();
            let expected = iconst(&mut g, want, ty.clone());
            assert_eq!(
                g.find(result),
                g.find(expected),
                "{op:?} {ty:?} {lhs} {rhs}"
            );
        }
    }

    // commutativity spike — Add chain of depth 10 stays reasonable
    // With canonical-ordering guard each Add(a,b) class gets at most 1 extra node,
    // so total classes <= 2*nodes, never approaches 50k for small programs.
    #[test]
    fn commutativity_spike_depth10() {
        let mut g = EGraph::with_rules();
        let base = g.add_op(PureOp::Iconst(1, Type::I64), &[]);
        let mut cur = base;
        for i in 2..=11i64 {
            let c = g.add_op(PureOp::Iconst(i, Type::I64), &[]);
            cur = g.add_op(PureOp::Add, &[cur, c]);
        }
        g.rebuild();
        let count = g.class_count();
        assert!(
            count < 50_000,
            "e-class count {count} exceeded blowup threshold"
        );
    }

    // Reassociation: (a + 3) + 5 should fold to a + 8
    #[test]
    fn reassociate_add_constants() {
        let mut g = EGraph::with_rules();
        let a = g.add_op(PureOp::Param(0, Type::I64), &[]);
        let c3 = iconst(&mut g, 3, Type::I64);
        let c5 = iconst(&mut g, 5, Type::I64);
        let inner = add(&mut g, a, c3);
        let outer = add(&mut g, inner, c5);
        // After reassociation + constant folding: (a+3)+5 = a+(3+5) = a+8
        let c8 = iconst(&mut g, 8, Type::I64);
        let expected = add(&mut g, a, c8);
        assert_eq!(g.find(outer), g.find(expected));
    }

    #[test]
    fn reassociate_bitwise_constants() {
        let mut g = EGraph::with_rules();
        let a = g.add_op(PureOp::Param(0, Type::I64), &[]);
        let c6 = iconst(&mut g, 6, Type::I64);
        let c3 = iconst(&mut g, 3, Type::I64);
        for (op, folded) in [(PureOp::And, 2), (PureOp::Or, 7), (PureOp::Xor, 5)] {
            let inner = g.add_op(op.clone(), &[a, c6]);
            let outer = g.add_op(op.clone(), &[inner, c3]);
            let folded = iconst(&mut g, folded, Type::I64);
            let expected = g.add_op(op.clone(), &[a, folded]);
            assert_eq!(g.find(outer), g.find(expected), "{op:?}");
        }
        let flipped = g.add_op(PureOp::Xor, &[a, c6]);
        let back = g.add_op(PureOp::Xor, &[flipped, c6]);
        assert_eq!(g.find(back), g.find(a));
    }

    // Shift combining: Shl(Shl(a, 2), 3) = Shl(a, 5)
    #[test]
    fn shift_combine_shl() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let c2 = iconst(&mut g, 2, Type::I64);
        let c3 = iconst(&mut g, 3, Type::I64);
        let inner = g.add_op(PureOp::Shl, &[a, c2]);
        let outer = g.add_op(PureOp::Shl, &[inner, c3]);
        g.rebuild();
        let c5 = iconst(&mut g, 5, Type::I64);
        let combined = g.add_op(PureOp::Shl, &[a, c5]);
        assert_eq!(g.find(outer), g.find(combined));
    }

    // Shift combining overflow guard: Shl(Shl(a, 32), 32) should NOT combine
    #[test]
    fn shift_combine_overflow_guard() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 1, Type::I64);
        let c32 = iconst(&mut g, 32, Type::I64);
        let inner = g.add_op(PureOp::Shl, &[a, c32]);
        let outer = g.add_op(PureOp::Shl, &[inner, c32]);
        g.rebuild();
        let c64 = iconst(&mut g, 64, Type::I64);
        let bad_combined = g.add_op(PureOp::Shl, &[a, c64]);
        // Should NOT be merged (64 > 63)
        assert_ne!(g.find(outer), g.find(bad_combined));
    }

    // Absorption: And(a, Or(a, b)) = a
    #[test]
    fn absorption_and_or() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let b = iconst(&mut g, 0x0F, Type::I64);
        let or_ab = g.add_op(PureOp::Or, &[a, b]);
        let and_result = g.add_op(PureOp::And, &[a, or_ab]);
        g.rebuild();
        assert_eq!(g.find(and_result), g.find(a));
    }

    // Absorption: Or(a, And(a, b)) = a
    #[test]
    fn absorption_or_and() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let b = iconst(&mut g, 0x0F, Type::I64);
        let and_ab = g.add_op(PureOp::And, &[a, b]);
        let or_result = g.add_op(PureOp::Or, &[a, and_ab]);
        g.rebuild();
        assert_eq!(g.find(or_result), g.find(a));
    }

    // ── Division/remainder identity tests ────────────────────────────────────

    #[test]
    fn sdiv_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let div = g.add_op(PureOp::SDiv, &[a, one]);
        g.rebuild();
        assert_eq!(g.find(div), g.find(a));
    }

    #[test]
    fn udiv_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let div = g.add_op(PureOp::UDiv, &[a, one]);
        g.rebuild();
        assert_eq!(g.find(div), g.find(a));
    }

    #[test]
    fn srem_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let rem = g.add_op(PureOp::SRem, &[a, one]);
        g.rebuild();
        let zero = iconst(&mut g, 0, Type::I64);
        assert_eq!(g.find(rem), g.find(zero));
    }

    #[test]
    fn urem_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let rem = g.add_op(PureOp::URem, &[a, one]);
        g.rebuild();
        let zero = iconst(&mut g, 0, Type::I64);
        assert_eq!(g.find(rem), g.find(zero));
    }

    #[test]
    fn sdiv_by_neg_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let div = g.add_op(PureOp::SDiv, &[a, neg1]);
        g.rebuild();
        // SDiv(a, -1) = Sub(0, a) = -42
        let zero = iconst(&mut g, 0, Type::I64);
        let neg = g.add_op(PureOp::Sub, &[zero, a]);
        assert_eq!(g.find(div), g.find(neg));
    }

    // ── Select simplification tests ──────────────────────────────────────────

    #[test]
    fn select_same_branches() {
        let mut g = EGraph::with_rules();
        let c1 = iconst(&mut g, 1, Type::I64);
        let c2 = iconst(&mut g, 2, Type::I64);
        let cond = g.add_op(PureOp::Icmp(crate::ir::condcode::CondCode::Eq), &[c1, c2]);
        let val = iconst(&mut g, 99, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Ne), &[cond, val, val]);
        g.rebuild();
        assert_eq!(g.find(sel), g.find(val));
    }

    // ── Comparison-select folding tests ─────────────────────────────────────

    #[test]
    fn icmp_eq_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Eq), &[a, a]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Eq), &[cond, t, f]);
        g.rebuild();
        // Eq(a, a) is always true: Select folds to t
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_ne_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Ne), &[a, a]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Ne), &[cond, t, f]);
        g.rebuild();
        // Ne(a, a) is always false: Select folds to f
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_slt_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Slt), &[a, a]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Slt), &[cond, t, f]);
        g.rebuild();
        // Slt(a, a) is always false: Select folds to f
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_slt_true() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 3, Type::I64);
        let b = iconst(&mut g, 5, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Slt), &[a, b]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Slt), &[cond, t, f]);
        g.rebuild();
        // 3 < 5 is true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_const_const_slt_false() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I64);
        let b = iconst(&mut g, 3, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Slt), &[a, b]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Slt), &[cond, t, f]);
        g.rebuild();
        // 5 < 3 is false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_ult_unsigned() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, -1, Type::I64);
        let b = iconst(&mut g, 1, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Ult), &[a, b]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Ult), &[cond, t, f]);
        g.rebuild();
        // -1 as u64 is u64::MAX, which is not < 1, so this is false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_eq_true() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let b = iconst(&mut g, 42, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Eq), &[a, b]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Eq), &[cond, t, f]);
        g.rebuild();
        // 42 == 42 is true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_sle_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Sle), &[a, a]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Sle), &[cond, t, f]);
        g.rebuild();
        // Sle(a, a) is always true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_uge_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Uge), &[a, a]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Uge), &[cond, t, f]);
        g.rebuild();
        // Uge(a, a) is always true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_ugt_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Ugt), &[a, a]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Ugt), &[cond, t, f]);
        g.rebuild();
        // Ugt(a, a) is always false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_sge() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I64);
        let b = iconst(&mut g, 3, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Sge), &[a, b]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Sge), &[cond, t, f]);
        g.rebuild();
        // 5 >= 3 is true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_const_const_ne_false() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let b = iconst(&mut g, 7, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Ne), &[a, b]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Ne), &[cond, t, f]);
        g.rebuild();
        // 7 != 7 is false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_ule() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 3, Type::I64);
        let b = iconst(&mut g, 3, Type::I64);
        let cond = g.add_op(PureOp::Icmp(CondCode::Ule), &[a, b]);
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add_op(PureOp::Select(CondCode::Ule), &[cond, t, f]);
        g.rebuild();
        // 3 <= 3 (unsigned) is true
        assert_eq!(g.find(sel), g.find(t));
    }

    // ── Extension folding tests ──────────────────────────────────────────────

    #[test]
    fn sext_sext_folds() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I8);
        let inner = g.add_op(PureOp::Sext(Type::I32), &[a]);
        let outer = g.add_op(PureOp::Sext(Type::I64), &[inner]);
        g.rebuild();
        // Sext(I64, Sext(I32, a)) = Sext(I64, a)
        let direct = g.add_op(PureOp::Sext(Type::I64), &[a]);
        assert_eq!(g.find(outer), g.find(direct));
    }

    #[test]
    fn zext_zext_folds() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I8);
        let inner = g.add_op(PureOp::Zext(Type::I32), &[a]);
        let outer = g.add_op(PureOp::Zext(Type::I64), &[inner]);
        g.rebuild();
        let direct = g.add_op(PureOp::Zext(Type::I64), &[a]);
        assert_eq!(g.find(outer), g.find(direct));
    }

    #[test]
    fn bits_moved_there_and_back_are_the_value() {
        let mut g = EGraph::with_rules();
        let x = g.add_op(PureOp::Param(0, Type::F64), &[]);
        let bits = g.add_op(PureOp::Bitcast(Type::I64), &[x]);
        let back = g.add_op(PureOp::Bitcast(Type::F64), &[bits]);
        g.rebuild();
        assert_eq!(g.find(back), g.find(x));
    }

    #[test]
    fn a_constant_taken_from_minus_zero_is_negated() {
        let mut g = EGraph::with_rules();
        let real = |g: &mut EGraph, x: f64| g.add_op(PureOp::Fconst(x.to_bits(), Type::F64), &[]);
        let (zero, minus_zero) = (real(&mut g, 0.0), real(&mut g, -0.0));
        let (x, minus_x) = (real(&mut g, 2.5), real(&mut g, -2.5));
        let of_x = g.add_op(PureOp::Fsub, &[minus_zero, x]);
        let of_zero = g.add_op(PureOp::Fsub, &[minus_zero, zero]);
        // `0.0 - 0.0` is `0.0`, or `-0.0` where the processor rounds down.
        let other = g.add_op(PureOp::Fsub, &[zero, zero]);
        g.rebuild();
        assert_eq!(g.find(of_x), g.find(minus_x));
        assert_eq!(g.find(of_zero), g.find(minus_zero));
        assert_ne!(g.find(other), g.find(minus_zero));
    }

    #[test]
    fn the_bits_of_a_constant_are_a_constant() {
        let mut g = EGraph::with_rules();
        let real = g.add_op(PureOp::Fconst(0xBF80_0000, Type::F32), &[]);
        let bits = g.add_op(PureOp::Bitcast(Type::I32), &[real]);
        let back = g.add_op(PureOp::Bitcast(Type::F32), &[bits]);
        g.rebuild();
        // A constant of a narrow type is kept sign-extended.
        let value = i64::from(0xBF80_0000_u32 as i32);
        assert_eq!(g.get_constant(bits), Some((value, Type::I32)));
        assert_eq!(g.find(back), g.find(real));
    }

    #[test]
    fn trunc_trunc_folds() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 1000, Type::I64);
        let inner = g.add_op(PureOp::Trunc(Type::I32), &[a]);
        let outer = g.add_op(PureOp::Trunc(Type::I8), &[inner]);
        g.rebuild();
        let direct = g.add_op(PureOp::Trunc(Type::I8), &[a]);
        assert_eq!(g.find(outer), g.find(direct));
    }

    // ── Bitwise complement tests ─────────────────────────────────────────────

    #[test]
    fn or_a_not_a_is_all_ones() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let not_a = g.add_op(PureOp::Xor, &[a, neg1]);
        let result = g.add_op(PureOp::Or, &[a, not_a]);
        g.rebuild();
        assert_eq!(g.find(result), g.find(neg1));
    }

    #[test]
    fn and_a_not_a_is_zero() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let not_a = g.add_op(PureOp::Xor, &[a, neg1]);
        let result = g.add_op(PureOp::And, &[a, not_a]);
        g.rebuild();
        let zero = iconst(&mut g, 0, Type::I64);
        assert_eq!(g.find(result), g.find(zero));
    }

    // ── Or annihilation test ─────────────────────────────────────────────────

    #[test]
    fn or_a_all_ones() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let result = g.add_op(PureOp::Or, &[a, neg1]);
        g.rebuild();
        assert_eq!(g.find(result), g.find(neg1));
    }

    // ── De Morgan's law tests ────────────────────────────────────────────────

    #[test]
    fn demorgan_not_and() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xF0, Type::I64);
        let b = iconst(&mut g, 0x0F, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let and_ab = g.add_op(PureOp::And, &[a, b]);
        // Not(And(a, b)) = Xor(And(a, b), -1)
        let not_and = g.add_op(PureOp::Xor, &[and_ab, neg1]);
        g.rebuild();
        // Should equal Or(Xor(a, -1), Xor(b, -1))
        let not_a = g.add_op(PureOp::Xor, &[a, neg1]);
        let not_b = g.add_op(PureOp::Xor, &[b, neg1]);
        let or_not = g.add_op(PureOp::Or, &[not_a, not_b]);
        assert_eq!(g.find(not_and), g.find(or_not));
    }

    #[test]
    fn demorgan_not_or() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xF0, Type::I64);
        let b = iconst(&mut g, 0x0F, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let or_ab = g.add_op(PureOp::Or, &[a, b]);
        let not_or = g.add_op(PureOp::Xor, &[or_ab, neg1]);
        g.rebuild();
        let not_a = g.add_op(PureOp::Xor, &[a, neg1]);
        let not_b = g.add_op(PureOp::Xor, &[b, neg1]);
        let and_not = g.add_op(PureOp::And, &[not_a, not_b]);
        assert_eq!(g.find(not_or), g.find(and_not));
    }

    // ── Cancellation ─────────────────────────────────────────────────────────

    #[test]
    fn a_term_of_both_sides_cancels() {
        let mut g = EGraph::with_rules();
        let [p, a, b] = [0, 1, 2].map(|i| g.add_op(PureOp::Param(i, Type::I64), &[]));
        let zero = iconst(&mut g, 0, Type::I64);
        let p_a = g.add_op(PureOp::Add, &[p, a]);
        let b_p = g.add_op(PureOp::Add, &[b, p]);
        let pairs = [
            ([p_a, p], a),
            ([p, p_a], g.add_op(PureOp::Sub, &[zero, a])),
            ([p_a, b_p], g.add_op(PureOp::Sub, &[a, b])),
            ([b_p, p_a], g.add_op(PureOp::Sub, &[b, a])),
        ];
        for (i, (sides, left)) in pairs.into_iter().enumerate() {
            let difference = g.add_op(PureOp::Sub, &sides);
            g.rebuild();
            assert_eq!(g.find(difference), g.find(left), "pair {i}");
        }
    }

    // ── Tests against zero ───────────────────────────────────────────────────

    /// `inner(p0, rhs) cc 0`, or with the zero first, selecting `p0` or `p1`;
    /// and the same select on a direct comparison of `direct`.
    fn zero_test_and_direct(
        cc: CondCode,
        inner: impl Fn(&mut EGraph, ClassId, ClassId) -> (ENode, (ClassId, ClassId)),
        zero_first: bool,
        ty: Type,
    ) -> (EGraph, [ClassId; 2], [ClassId; 2]) {
        let mut g = EGraph::with_rules();
        let [a, b] = [0, 1].map(|i| g.add_op(PureOp::Param(i, ty.clone()), &[]));
        let zero = iconst(&mut g, 0, ty);
        let (node, direct) = inner(&mut g, a, b);
        let value = g.add(node);
        let tested = if zero_first {
            (zero, value)
        } else {
            (value, zero)
        };
        let mut flags = [ClassId::NONE; 2];
        let mut selects = [ClassId::NONE; 2];
        for (i, (x, y)) in [tested, direct].into_iter().enumerate() {
            flags[i] = g.add_op(PureOp::Icmp(cc), &[x, y]);
            selects[i] = g.add_op(PureOp::Select(cc), &[flags[i], a, b]);
        }
        g.rebuild();
        (g, flags, selects)
    }

    fn node(op: PureOp, x: ClassId, y: ClassId) -> ENode {
        ENode {
            op: Op::Pure(op),
            children: smallvec![x, y],
        }
    }

    #[test]
    fn a_zero_test_of_a_difference_or_sum_selects_as_the_direct_comparison() {
        for cc in [CondCode::Eq, CondCode::Ne] {
            for zero_first in [false, true] {
                let (mut g, flags, selects) = zero_test_and_direct(
                    cc,
                    |_, a, b| (node(PureOp::Sub, a, b), (a, b)),
                    zero_first,
                    Type::I32,
                );
                assert_eq!(g.find(selects[0]), g.find(selects[1]), "sub {cc:?}");
                assert_ne!(
                    g.find(flags[0]),
                    g.find(flags[1]),
                    "the flags differ in sign when the difference overflows"
                );
                for k in [7, i32::MIN as i64] {
                    let (mut g, flags, selects) = zero_test_and_direct(
                        cc,
                        |g, a, _| {
                            let k_class = iconst(g, k, Type::I32);
                            let neg = iconst(g, (k as i32).wrapping_neg() as i64, Type::I32);
                            (node(PureOp::Add, k_class, a), (a, neg))
                        },
                        zero_first,
                        Type::I32,
                    );
                    assert_eq!(g.find(selects[0]), g.find(selects[1]), "add {k} {cc:?}");
                    assert_ne!(g.find(flags[0]), g.find(flags[1]));
                }
            }
        }
    }

    /// `a - b > 0` is not `a > b` when the difference overflows.
    #[test]
    fn an_ordering_against_zero_is_left_alone() {
        let (mut g, flags, selects) = zero_test_and_direct(
            CondCode::Sgt,
            |_, a, b| (node(PureOp::Sub, a, b), (a, b)),
            false,
            Type::I64,
        );
        assert_ne!(g.find(selects[0]), g.find(selects[1]));
        assert_ne!(g.find(flags[0]), g.find(flags[1]));
    }

    // ── Negation distribution test ───────────────────────────────────────────

    #[test]
    fn neg_distributes_over_add() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 3, Type::I64);
        let b = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let sum = add(&mut g, a, b);
        let neg_sum = g.add_op(PureOp::Sub, &[zero, sum]);
        g.rebuild();
        // Sub(0, Add(a, b)) = Add(Sub(0, a), Sub(0, b))
        let neg_a = g.add_op(PureOp::Sub, &[zero, a]);
        let neg_b = g.add_op(PureOp::Sub, &[zero, b]);
        let distributed = add(&mut g, neg_a, neg_b);
        assert_eq!(g.find(neg_sum), g.find(distributed));
    }
}
