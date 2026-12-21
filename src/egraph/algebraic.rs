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
    egraph.add(ENode {
        op: Op::Pure(PureOp::Iconst(val, ty)),
        children: smallvec![],
    })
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
    ("double_negation", double_negation),
    ("constant_folding", constant_folding),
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
    ("sub_zero_eq_ne", sub_zero_eq_ne),
    ("add_const_zero_eq_ne", add_const_zero_eq_ne),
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

/// `Icmp(Eq/Ne, Sub(a, b), 0)` → `Icmp(Eq/Ne, a, b)` (and the symmetric form).
///
/// Only `Eq`/`Ne` — the rewrite is unsafe for signed ordering comparisons
/// because `a - b` can overflow, so `Sgt((a - b), 0)` differs from `Sgt(a, b)`
/// when overflow occurs. Equality is immune: `(a - b) == 0` iff `a == b` in
/// wrapping arithmetic.
fn sub_zero_eq_ne(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    icmp_zero(egraph, snap, Op::Pure(PureOp::Sub), |_, a, b| Some((a, b)))
}

/// `Icmp(Eq/Ne, <inner_op>(x, y), 0)` → `Icmp(Eq/Ne, ..)` over whatever
/// `rewrite` makes of `(x, y)`, and the symmetric form with the zero on the
/// left, because `Eq`/`Ne` are symmetric in operand order.
///
/// `rewrite` returns the pair the new comparison names, or `None` to leave that
/// node alone -- the scan then moves on to the next node of the class. The
/// first node it rewrites is the answer.
fn icmp_zero(
    egraph: &mut EGraph,
    snap: &NodeSnap,
    inner_op: Op,
    rewrite: impl Fn(&mut EGraph, ClassId, ClassId) -> Option<(ClassId, ClassId)>,
) -> Equivalents {
    let Op::Pure(PureOp::Icmp(cc)) = &snap.op else {
        return smallvec![];
    };
    if !matches!(cc, CondCode::Eq | CondCode::Ne) || snap.children.len() != 2 {
        return smallvec![];
    }
    let lhs = snap.children[0];
    let rhs = snap.children[1];

    let inner_side = if is_constant(egraph, rhs, 0) {
        lhs
    } else if is_constant(egraph, lhs, 0) {
        rhs
    } else {
        return smallvec![];
    };

    for node in class_nodes(egraph, inner_side) {
        if node.op != inner_op || node.children.len() != 2 {
            continue;
        }
        let Some((a, b)) = rewrite(egraph, node.children[0], node.children[1]) else {
            continue;
        };
        let new_icmp = egraph.add(ENode {
            op: Op::Pure(PureOp::Icmp(*cc)),
            children: smallvec![a, b],
        });
        return smallvec![new_icmp];
    }
    smallvec![]
}

/// `Icmp(Eq/Ne, Add(a, k), 0)` → `Icmp(Eq/Ne, a, -k)` (and the symmetric form,
/// including the commuted `Add(k, a)` variant). Only fires when `k` is a
/// constant whose wrapping negation has the same type as `a`.
///
/// Safe because `a + k == 0` iff `a == -k` in wrapping arithmetic — true for
/// every `k`, including `i64::MIN` (where `-k` wraps back to `i64::MIN` and
/// the identity still holds). As with the Sub rule, only `Eq`/`Ne` — signed
/// ordering is unsafe across `Add`'s overflow.
///
/// After the rewrite, if the resulting constant fits in `i32`, the `X86CmpI`
/// isel rule fires and the compare lowers to `cmp r, imm` with no separate
/// materialized iconst.
fn add_const_zero_eq_ne(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    icmp_zero(egraph, snap, Op::Pure(PureOp::Add), |egraph, x, y| {
        let (var, k_class) = match (egraph.get_constant(x), egraph.get_constant(y)) {
            (Some(_), None) => (y, x),
            (None, Some(_)) => (x, y),
            _ => return None, // both const (already folded) or neither
        };
        let (k, k_ty) = egraph.get_constant(k_class)?;

        // `-k` with two's-complement wraparound keeps the identity correct.
        let neg_k = egraph.add(ENode {
            op: Op::Pure(PureOp::Iconst(k.wrapping_neg(), k_ty)),
            children: smallvec![],
        });
        Some((var, neg_k))
    })
}

// ── Identity rules ────────────────────────────────────────────────────────────

/// `Add/Or(a, 0) = a`, `Mul(a, 1) = a`, `And(a, -1) = a`, in either operand order.
fn identity(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let neutral = match &snap.op {
        Op::Pure(PureOp::Add | PureOp::Or) => 0,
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
    if is_constant(egraph, lhs, neutral) {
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

fn constant_folding(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.children.len() != 2 {
        return smallvec![];
    }
    let Some((lv, lty)) = egraph.get_constant(snap.children[0]) else {
        return smallvec![];
    };
    let Some((rv, _rty)) = egraph.get_constant(snap.children[1]) else {
        return smallvec![];
    };

    // A constant is held sign-extended from its width, so an I32 `0xfffffff9`
    // arrives as `-7`. An unsigned operation is over the value's own width and
    // must not see the sign bits above it: as a `u64`, `0xfffffff9u / 2` is
    // `0x7ffffffffffffffc`, whose low half is `0xfffffffc` where C has
    // `0x7ffffffc`. The signed operations are right on the extended value.
    let unsigned = |v: i64| v as u64 & type_mask(&lty);
    let result: Option<i64> = match &snap.op {
        Op::Pure(PureOp::Add) => Some(lv.wrapping_add(rv)),
        Op::Pure(PureOp::Sub) => Some(lv.wrapping_sub(rv)),
        Op::Pure(PureOp::Mul) => Some(lv.wrapping_mul(rv)),
        Op::Pure(PureOp::UDiv) if rv != 0 => Some((unsigned(lv) / unsigned(rv)) as i64),
        Op::Pure(PureOp::SDiv) if rv != 0 => Some(lv.wrapping_div(rv)),
        Op::Pure(PureOp::URem) if rv != 0 => Some((unsigned(lv) % unsigned(rv)) as i64),
        Op::Pure(PureOp::SRem) if rv != 0 => Some(lv.wrapping_rem(rv)),
        Op::Pure(PureOp::And) => Some(lv & rv),
        Op::Pure(PureOp::Or) => Some(lv | rv),
        Op::Pure(PureOp::Xor) => Some(lv ^ rv),
        Op::Pure(PureOp::Shl) if (0..64).contains(&rv) => Some(lv.wrapping_shl(rv as u32)),
        Op::Pure(PureOp::Shr) if (0..64).contains(&rv) => Some((unsigned(lv) >> rv) as i64),
        Op::Pure(PureOp::Sar) if (0..64).contains(&rv) => Some(lv.wrapping_shr(rv as u32)),
        _ => None,
    };

    match result {
        Some(folded) => {
            let folded = mask_to_type(folded, &lty);
            smallvec![make_iconst(egraph, folded, lty)]
        }
        None => smallvec![],
    }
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
    smallvec![egraph.add(ENode {
        op: snap.op.clone(),
        children: smallvec![b, a],
    })]
}

// ── Reassociation rules ───────────────────────────────────────────────────────

/// `Add(Add(a, b), c) = Add(a, Add(b, c))`, and the same for `Mul`, when `b` and
/// `c` are constants and `a` is not.
///
/// That targets `(a + 3) + 5 -> a + 8` where `a` is a non-constant expression.
/// If all three are constants, constant folding already handles it, and
/// allowing reassociation on all-constant chains (e.g., 20 chained adds of
/// constants) causes combinatorial blowup via interaction with commutativity.
fn reassociation(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if !matches!(snap.op, Op::Pure(PureOp::Add | PureOp::Mul)) || snap.children.len() != 2 {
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

        let bc = egraph.add(ENode {
            op: snap.op.clone(),
            children: smallvec![b, c],
        });
        equal.push(egraph.add(ENode {
            op: snap.op.clone(),
            children: smallvec![a, bc],
        }));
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
        equal.push(egraph.add(ENode {
            op: snap.op.clone(),
            children: smallvec![a, combined_const],
        }));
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
            smallvec![egraph.add(ENode {
                op: Op::Pure(PureOp::Sub),
                children: smallvec![zero, a],
            })]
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
        // Float-specific conditions: can't evaluate for integers
        CondCode::Parity | CondCode::NotParity | CondCode::OrdEq | CondCode::UnordNe => None,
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
        equal.push(egraph.add(ENode {
            op: snap.op.clone(),
            children: smallvec![inner.children[0]],
        }));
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
        let not_a = egraph.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![inner_node.children[0], neg_child],
        });
        let not_b = egraph.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![inner_node.children[1], neg_child],
        });
        equal.push(egraph.add(ENode {
            op: target_op,
            children: smallvec![not_a, not_b],
        }));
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
        let neg_a = egraph.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![zero, inner.children[0]],
        });
        let neg_b = egraph.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![zero, inner.children[1]],
        });
        equal.push(egraph.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![neg_a, neg_b],
        }));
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
        g.add(ENode {
            op: Op::Pure(PureOp::Iconst(v, ty)),
            children: smallvec![],
        })
    }

    fn add(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![a, b],
        })
    }

    fn mul(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add(ENode {
            op: Op::Pure(PureOp::Mul),
            children: smallvec![a, b],
        })
    }

    fn xor(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![a, b],
        })
    }

    // 4.9: Add(x, 0) merges with x
    #[test]
    fn add_identity_zero() {
        let mut g = EGraph::with_rules();
        let x = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let result = add(&mut g, x, zero);
        g.rebuild();
        assert_eq!(g.find(result), g.find(x));
    }

    // 4.9: Mul(x, 0) merges with Iconst(0)
    #[test]
    fn mul_annihilation_zero() {
        let mut g = EGraph::with_rules();
        let x = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let result = mul(&mut g, x, zero);
        g.rebuild();
        assert_eq!(g.find(result), g.find(zero));
    }

    // 4.9: Xor(x, x) merges with Iconst(0)
    #[test]
    fn xor_inverse() {
        let mut g = EGraph::with_rules();
        let x = iconst(&mut g, 42, Type::I64);
        let result = xor(&mut g, x, x);
        g.rebuild();
        let zero = iconst(&mut g, 0, Type::I64);
        assert_eq!(g.find(result), g.find(zero));
    }

    // 4.9: constant fold Add(Iconst(3), Iconst(7)) => Iconst(10)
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
            let result = g.add(ENode {
                op: Op::Pure(op.clone()),
                children: smallvec![l, r],
            });
            g.rebuild();
            let expected = iconst(&mut g, want, ty.clone());
            assert_eq!(
                g.find(result),
                g.find(expected),
                "{op:?} {ty:?} {lhs} {rhs}"
            );
        }
    }

    // 4.7a: commutativity spike — Add chain of depth 10 stays reasonable
    // With canonical-ordering guard each Add(a,b) class gets at most 1 extra node,
    // so total classes <= 2*nodes, never approaches 50k for small programs.
    #[test]
    fn commutativity_spike_depth10() {
        let mut g = EGraph::with_rules();
        let base = g.add(ENode {
            op: Op::Pure(PureOp::Iconst(1, Type::I64)),
            children: smallvec![],
        });
        let mut cur = base;
        for i in 2..=11i64 {
            let c = g.add(ENode {
                op: Op::Pure(PureOp::Iconst(i, Type::I64)),
                children: smallvec![],
            });
            cur = g.add(ENode {
                op: Op::Pure(PureOp::Add),
                children: smallvec![cur, c],
            });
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
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I64)),
            children: smallvec![],
        });
        let c3 = iconst(&mut g, 3, Type::I64);
        let c5 = iconst(&mut g, 5, Type::I64);
        let inner = add(&mut g, a, c3);
        let outer = add(&mut g, inner, c5);
        // After reassociation + constant folding: (a+3)+5 = a+(3+5) = a+8
        let c8 = iconst(&mut g, 8, Type::I64);
        let expected = add(&mut g, a, c8);
        assert_eq!(g.find(outer), g.find(expected));
    }

    // Shift combining: Shl(Shl(a, 2), 3) = Shl(a, 5)
    #[test]
    fn shift_combine_shl() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let c2 = iconst(&mut g, 2, Type::I64);
        let c3 = iconst(&mut g, 3, Type::I64);
        let inner = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![a, c2],
        });
        let outer = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![inner, c3],
        });
        g.rebuild();
        let c5 = iconst(&mut g, 5, Type::I64);
        let combined = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![a, c5],
        });
        assert_eq!(g.find(outer), g.find(combined));
    }

    // Shift combining overflow guard: Shl(Shl(a, 32), 32) should NOT combine
    #[test]
    fn shift_combine_overflow_guard() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 1, Type::I64);
        let c32 = iconst(&mut g, 32, Type::I64);
        let inner = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![a, c32],
        });
        let outer = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![inner, c32],
        });
        g.rebuild();
        let c64 = iconst(&mut g, 64, Type::I64);
        let bad_combined = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![a, c64],
        });
        // Should NOT be merged (64 > 63)
        assert_ne!(g.find(outer), g.find(bad_combined));
    }

    // Absorption: And(a, Or(a, b)) = a
    #[test]
    fn absorption_and_or() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let b = iconst(&mut g, 0x0F, Type::I64);
        let or_ab = g.add(ENode {
            op: Op::Pure(PureOp::Or),
            children: smallvec![a, b],
        });
        let and_result = g.add(ENode {
            op: Op::Pure(PureOp::And),
            children: smallvec![a, or_ab],
        });
        g.rebuild();
        assert_eq!(g.find(and_result), g.find(a));
    }

    // Absorption: Or(a, And(a, b)) = a
    #[test]
    fn absorption_or_and() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let b = iconst(&mut g, 0x0F, Type::I64);
        let and_ab = g.add(ENode {
            op: Op::Pure(PureOp::And),
            children: smallvec![a, b],
        });
        let or_result = g.add(ENode {
            op: Op::Pure(PureOp::Or),
            children: smallvec![a, and_ab],
        });
        g.rebuild();
        assert_eq!(g.find(or_result), g.find(a));
    }

    // ── Division/remainder identity tests ────────────────────────────────────

    #[test]
    fn sdiv_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let div = g.add(ENode {
            op: Op::Pure(PureOp::SDiv),
            children: smallvec![a, one],
        });
        g.rebuild();
        assert_eq!(g.find(div), g.find(a));
    }

    #[test]
    fn udiv_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let div = g.add(ENode {
            op: Op::Pure(PureOp::UDiv),
            children: smallvec![a, one],
        });
        g.rebuild();
        assert_eq!(g.find(div), g.find(a));
    }

    #[test]
    fn srem_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let rem = g.add(ENode {
            op: Op::Pure(PureOp::SRem),
            children: smallvec![a, one],
        });
        g.rebuild();
        let zero = iconst(&mut g, 0, Type::I64);
        assert_eq!(g.find(rem), g.find(zero));
    }

    #[test]
    fn urem_by_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let one = iconst(&mut g, 1, Type::I64);
        let rem = g.add(ENode {
            op: Op::Pure(PureOp::URem),
            children: smallvec![a, one],
        });
        g.rebuild();
        let zero = iconst(&mut g, 0, Type::I64);
        assert_eq!(g.find(rem), g.find(zero));
    }

    #[test]
    fn sdiv_by_neg_one() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let div = g.add(ENode {
            op: Op::Pure(PureOp::SDiv),
            children: smallvec![a, neg1],
        });
        g.rebuild();
        // SDiv(a, -1) = Sub(0, a) = -42
        let zero = iconst(&mut g, 0, Type::I64);
        let neg = g.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![zero, a],
        });
        assert_eq!(g.find(div), g.find(neg));
    }

    // ── Select simplification tests ──────────────────────────────────────────

    #[test]
    fn select_same_branches() {
        let mut g = EGraph::with_rules();
        let c1 = iconst(&mut g, 1, Type::I64);
        let c2 = iconst(&mut g, 2, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(crate::ir::condcode::CondCode::Eq)),
            children: smallvec![c1, c2],
        });
        let val = iconst(&mut g, 99, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Ne)),
            children: smallvec![cond, val, val],
        });
        g.rebuild();
        assert_eq!(g.find(sel), g.find(val));
    }

    // ── Comparison-select folding tests ─────────────────────────────────────

    #[test]
    fn icmp_eq_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![a, a],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Eq)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // Eq(a, a) is always true: Select folds to t
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_ne_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
            children: smallvec![a, a],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Ne)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // Ne(a, a) is always false: Select folds to f
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_slt_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Slt)),
            children: smallvec![a, a],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Slt)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // Slt(a, a) is always false: Select folds to f
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_slt_true() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 3, Type::I64);
        let b = iconst(&mut g, 5, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Slt)),
            children: smallvec![a, b],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Slt)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // 3 < 5 is true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_const_const_slt_false() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I64);
        let b = iconst(&mut g, 3, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Slt)),
            children: smallvec![a, b],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Slt)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // 5 < 3 is false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_ult_unsigned() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, -1, Type::I64);
        let b = iconst(&mut g, 1, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ult)),
            children: smallvec![a, b],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Ult)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // -1 as u64 is u64::MAX, which is not < 1, so this is false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_eq_true() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 42, Type::I64);
        let b = iconst(&mut g, 42, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![a, b],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Eq)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // 42 == 42 is true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_sle_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Sle)),
            children: smallvec![a, a],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Sle)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // Sle(a, a) is always true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_uge_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Uge)),
            children: smallvec![a, a],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Uge)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // Uge(a, a) is always true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_ugt_same_operand_folds_select() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ugt)),
            children: smallvec![a, a],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Ugt)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // Ugt(a, a) is always false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_sge() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I64);
        let b = iconst(&mut g, 3, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Sge)),
            children: smallvec![a, b],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Sge)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // 5 >= 3 is true
        assert_eq!(g.find(sel), g.find(t));
    }

    #[test]
    fn icmp_const_const_ne_false() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 7, Type::I64);
        let b = iconst(&mut g, 7, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
            children: smallvec![a, b],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Ne)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // 7 != 7 is false
        assert_eq!(g.find(sel), g.find(f));
    }

    #[test]
    fn icmp_const_const_ule() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 3, Type::I64);
        let b = iconst(&mut g, 3, Type::I64);
        let cond = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ule)),
            children: smallvec![a, b],
        });
        let t = iconst(&mut g, 1, Type::I64);
        let f = iconst(&mut g, 0, Type::I64);
        let sel = g.add(ENode {
            op: Op::Pure(PureOp::Select(CondCode::Ule)),
            children: smallvec![cond, t, f],
        });
        g.rebuild();
        // 3 <= 3 (unsigned) is true
        assert_eq!(g.find(sel), g.find(t));
    }

    // ── Extension folding tests ──────────────────────────────────────────────

    #[test]
    fn sext_sext_folds() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I8);
        let inner = g.add(ENode {
            op: Op::Pure(PureOp::Sext(Type::I32)),
            children: smallvec![a],
        });
        let outer = g.add(ENode {
            op: Op::Pure(PureOp::Sext(Type::I64)),
            children: smallvec![inner],
        });
        g.rebuild();
        // Sext(I64, Sext(I32, a)) = Sext(I64, a)
        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Sext(Type::I64)),
            children: smallvec![a],
        });
        assert_eq!(g.find(outer), g.find(direct));
    }

    #[test]
    fn zext_zext_folds() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 5, Type::I8);
        let inner = g.add(ENode {
            op: Op::Pure(PureOp::Zext(Type::I32)),
            children: smallvec![a],
        });
        let outer = g.add(ENode {
            op: Op::Pure(PureOp::Zext(Type::I64)),
            children: smallvec![inner],
        });
        g.rebuild();
        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Zext(Type::I64)),
            children: smallvec![a],
        });
        assert_eq!(g.find(outer), g.find(direct));
    }

    #[test]
    fn trunc_trunc_folds() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 1000, Type::I64);
        let inner = g.add(ENode {
            op: Op::Pure(PureOp::Trunc(Type::I32)),
            children: smallvec![a],
        });
        let outer = g.add(ENode {
            op: Op::Pure(PureOp::Trunc(Type::I8)),
            children: smallvec![inner],
        });
        g.rebuild();
        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Trunc(Type::I8)),
            children: smallvec![a],
        });
        assert_eq!(g.find(outer), g.find(direct));
    }

    // ── Bitwise complement tests ─────────────────────────────────────────────

    #[test]
    fn or_a_not_a_is_all_ones() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let not_a = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![a, neg1],
        });
        let result = g.add(ENode {
            op: Op::Pure(PureOp::Or),
            children: smallvec![a, not_a],
        });
        g.rebuild();
        assert_eq!(g.find(result), g.find(neg1));
    }

    #[test]
    fn and_a_not_a_is_zero() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xFF, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let not_a = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![a, neg1],
        });
        let result = g.add(ENode {
            op: Op::Pure(PureOp::And),
            children: smallvec![a, not_a],
        });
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
        let result = g.add(ENode {
            op: Op::Pure(PureOp::Or),
            children: smallvec![a, neg1],
        });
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
        let and_ab = g.add(ENode {
            op: Op::Pure(PureOp::And),
            children: smallvec![a, b],
        });
        // Not(And(a, b)) = Xor(And(a, b), -1)
        let not_and = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![and_ab, neg1],
        });
        g.rebuild();
        // Should equal Or(Xor(a, -1), Xor(b, -1))
        let not_a = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![a, neg1],
        });
        let not_b = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![b, neg1],
        });
        let or_not = g.add(ENode {
            op: Op::Pure(PureOp::Or),
            children: smallvec![not_a, not_b],
        });
        assert_eq!(g.find(not_and), g.find(or_not));
    }

    #[test]
    fn demorgan_not_or() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 0xF0, Type::I64);
        let b = iconst(&mut g, 0x0F, Type::I64);
        let neg1 = iconst(&mut g, -1, Type::I64);
        let or_ab = g.add(ENode {
            op: Op::Pure(PureOp::Or),
            children: smallvec![a, b],
        });
        let not_or = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![or_ab, neg1],
        });
        g.rebuild();
        let not_a = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![a, neg1],
        });
        let not_b = g.add(ENode {
            op: Op::Pure(PureOp::Xor),
            children: smallvec![b, neg1],
        });
        let and_not = g.add(ENode {
            op: Op::Pure(PureOp::And),
            children: smallvec![not_a, not_b],
        });
        assert_eq!(g.find(not_or), g.find(and_not));
    }

    // ── Icmp(Eq/Ne, Sub(a,b), 0) rewrite tests ───────────────────────────────

    #[test]
    fn icmp_eq_sub_zero_rewrites_to_icmp_eq_ab() {
        use crate::ir::condcode::CondCode;
        let mut g = EGraph::with_rules();
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I64)),
            children: smallvec![],
        });
        let b = g.add(ENode {
            op: Op::Pure(PureOp::Param(1, Type::I64)),
            children: smallvec![],
        });
        let zero = iconst(&mut g, 0, Type::I64);
        let diff = g.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![a, b],
        });
        let eq = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![diff, zero],
        });
        g.rebuild();

        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![a, b],
        });
        assert_eq!(g.find(eq), g.find(direct));
    }

    #[test]
    fn icmp_ne_zero_sub_symmetric() {
        use crate::ir::condcode::CondCode;
        let mut g = EGraph::with_rules();
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I32)),
            children: smallvec![],
        });
        let b = g.add(ENode {
            op: Op::Pure(PureOp::Param(1, Type::I32)),
            children: smallvec![],
        });
        let zero = iconst(&mut g, 0, Type::I32);
        let diff = g.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![a, b],
        });
        // RHS-first form: Icmp(Ne, 0, Sub(a, b))
        let ne = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
            children: smallvec![zero, diff],
        });
        g.rebuild();

        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
            children: smallvec![a, b],
        });
        assert_eq!(g.find(ne), g.find(direct));
    }

    // ── Icmp(Eq/Ne, Add(a,k), 0) rewrite tests ───────────────────────────────

    #[test]
    fn icmp_eq_add_const_zero_rewrites_to_cmp_with_neg_const() {
        use crate::ir::condcode::CondCode;
        let mut g = EGraph::with_rules();
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I64)),
            children: smallvec![],
        });
        let k = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let sum = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![a, k],
        });
        let eq = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![sum, zero],
        });
        g.rebuild();

        let neg5 = iconst(&mut g, -5, Type::I64);
        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![a, neg5],
        });
        assert_eq!(g.find(eq), g.find(direct));
    }

    #[test]
    fn icmp_ne_zero_add_const_symmetric_and_commuted() {
        // Icmp(Ne, 0, Add(k, a)) — zero on the LHS, constant on the left of Add.
        use crate::ir::condcode::CondCode;
        let mut g = EGraph::with_rules();
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I32)),
            children: smallvec![],
        });
        let k = iconst(&mut g, 7, Type::I32);
        let zero = iconst(&mut g, 0, Type::I32);
        let sum = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![k, a], // commuted: k on left
        });
        let ne = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
            children: smallvec![zero, sum],
        });
        g.rebuild();

        let neg7 = iconst(&mut g, -7, Type::I32);
        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
            children: smallvec![a, neg7],
        });
        assert_eq!(g.find(ne), g.find(direct));
    }

    #[test]
    fn icmp_eq_add_const_int_min_wraparound() {
        // k = i64::MIN; -k wraps back to i64::MIN. The identity
        // `a + MIN == 0 iff a == -MIN == MIN` still holds.
        use crate::ir::condcode::CondCode;
        let mut g = EGraph::with_rules();
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I64)),
            children: smallvec![],
        });
        let k = iconst(&mut g, i64::MIN, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let sum = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![a, k],
        });
        let eq = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![sum, zero],
        });
        g.rebuild();

        // -i64::MIN == i64::MIN under wrapping — the rewrite targets the same class.
        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Eq)),
            children: smallvec![a, k],
        });
        assert_eq!(g.find(eq), g.find(direct));
    }

    #[test]
    fn icmp_sgt_add_const_zero_not_rewritten() {
        // Signed ordering: overflow in the Add makes `a + k > 0` diverge from
        // `a > -k`. Rule must leave it alone.
        use crate::ir::condcode::CondCode;
        let mut g = EGraph::with_rules();
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I64)),
            children: smallvec![],
        });
        let k = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let sum = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![a, k],
        });
        let sgt = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Sgt)),
            children: smallvec![sum, zero],
        });
        g.rebuild();

        let neg5 = iconst(&mut g, -5, Type::I64);
        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Sgt)),
            children: smallvec![a, neg5],
        });
        assert_ne!(g.find(sgt), g.find(direct));
    }

    #[test]
    fn icmp_sgt_sub_zero_not_rewritten() {
        // Signed ordering across Sub's overflow is NOT equivalent: leave alone.
        use crate::ir::condcode::CondCode;
        let mut g = EGraph::with_rules();
        let a = g.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I64)),
            children: smallvec![],
        });
        let b = g.add(ENode {
            op: Op::Pure(PureOp::Param(1, Type::I64)),
            children: smallvec![],
        });
        let zero = iconst(&mut g, 0, Type::I64);
        let diff = g.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![a, b],
        });
        let sgt = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Sgt)),
            children: smallvec![diff, zero],
        });
        g.rebuild();

        let direct = g.add(ENode {
            op: Op::Pure(PureOp::Icmp(CondCode::Sgt)),
            children: smallvec![a, b],
        });
        // Must NOT be merged.
        assert_ne!(g.find(sgt), g.find(direct));
    }

    // ── Negation distribution test ───────────────────────────────────────────

    #[test]
    fn neg_distributes_over_add() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 3, Type::I64);
        let b = iconst(&mut g, 5, Type::I64);
        let zero = iconst(&mut g, 0, Type::I64);
        let sum = add(&mut g, a, b);
        let neg_sum = g.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![zero, sum],
        });
        g.rebuild();
        // Sub(0, Add(a, b)) = Add(Sub(0, a), Sub(0, b))
        let neg_a = g.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![zero, a],
        });
        let neg_b = g.add(ENode {
            op: Op::Pure(PureOp::Sub),
            children: smallvec![zero, b],
        });
        let distributed = add(&mut g, neg_a, neg_b);
        assert_eq!(g.find(neg_sum), g.find(distributed));
    }
}
