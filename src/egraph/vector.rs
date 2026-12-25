//! Rewrite rules for lane-wise vector values (`ir::vector`).
//!
//! Two kinds, as for scalars. `RULES` states equalities between pure vector
//! values -- the forms SSE2 lacks written as forms it has: a multiply by a
//! constant as shifts and adds, a byte shift as a word shift and a mask, a splat
//! of a constant as a constant. `isel` gives each pure op the SSE2
//! instruction that computes it. Extraction then chooses among every form a
//! class holds by the cost model, which is the point of stating them as
//! equalities rather than lowering one fixed sequence.

use std::iter;

use smallvec::smallvec;

use crate::egraph::egraph::{EGraph, NodeSnap};
use crate::egraph::rewrite::{Equivalents, NodeRule};
use crate::ir::op::{ClassId, MachOp, Op, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{FloatLanes, IntExtreme, Lanes, SseOp, VecOp};

/// The pure-level equalities, run with the other algebraic families.
pub(crate) const RULES: &[(&str, NodeRule)] = &[
    ("vec_identity", identity),
    ("vec_splat_const", splat_const),
    ("vec_splat_float_const", splat_float_const),
    ("vec_mul_const", mul_const),
    ("vec_fold_offset", fold_offset),
    ("vec_byte_shift", byte_shift),
    ("vec_mul_dwords", mul_dwords),
    ("vec_and_not", and_not),
    ("vec_extreme", extreme),
];

fn vec_node(egraph: &mut EGraph, op: VecOp, children: &[ClassId]) -> ClassId {
    egraph.add_op(PureOp::Vec(op), children)
}

fn sse_node(egraph: &mut EGraph, op: SseOp, children: &[ClassId]) -> ClassId {
    egraph.add_op(MachOp::X86Sse(op), children)
}

/// The constant with `bits` in every 16 bytes, as wide as `like`.
fn const_like(egraph: &mut EGraph, like: ClassId, bits: u128) -> ClassId {
    let half = vec_node(egraph, VecOp::Const(bits), &[]);
    let like = egraph.find_immutable(like);
    if egraph.class(like).ty == Type::V256 {
        vec_node(egraph, VecOp::Twice, &[half])
    } else {
        half
    }
}

/// The one value every lane of `class` holds, if it is a constant whose lanes
/// (as `lanes` divides it) are all equal.
fn uniform_lane(egraph: &EGraph, class: ClassId, lanes: Lanes) -> Option<u64> {
    let bits = const_bits(egraph, class)?;
    let mask = (1u128 << lanes.lane_bits()) - 1;
    let lane = bits & mask;
    (lanes.splat_bits(lane as i64) == bits).then_some(lane as u64)
}

/// The constant a class holds, if it holds one: of a `V256`, that of both halves.
fn const_bits(egraph: &EGraph, class: ClassId) -> Option<u128> {
    let class = egraph.find_immutable(class);
    egraph.class(class).nodes.iter().find_map(|n| match n.op {
        Op::Pure(PureOp::Vec(VecOp::Const(bits))) => Some(bits),
        Op::Pure(PureOp::Vec(VecOp::Twice)) => const_bits(egraph, n.children[0]),
        _ => None,
    })
}

/// An operand that leaves the other unchanged, or decides the result alone:
/// `x & ~0` and `x | 0`, `x ^ 0`, `x + 0`, `x - 0` are `x`, and `x & 0` is
/// zero. The mask is the common case -- `(..) & 255` stored to a byte is the
/// identity in byte lanes, where the scalar code needed it.
fn identity(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Vec(ref v)) = snap.op else {
        return smallvec![];
    };
    if snap.children.len() != 2 {
        return smallvec![];
    }
    let (a, b) = (snap.children[0], snap.children[1]);
    let (ka, kb) = (const_bits(egraph, a), const_bits(egraph, b));
    let commutes = !matches!(v, VecOp::Sub(_));
    // `x op k`, with `k` on either side for the ops that commute.
    let (x, k) = match (ka, kb) {
        (_, Some(k)) => (a, k),
        (Some(k), None) if commutes => (b, k),
        _ => return smallvec![],
    };
    match (v, k) {
        (VecOp::And, u128::MAX) | (VecOp::Or | VecOp::Xor | VecOp::Add(_) | VecOp::Sub(_), 0) => {
            smallvec![x]
        }
        (VecOp::And, 0) => smallvec![const_like(egraph, x, 0)],
        _ => smallvec![],
    }
}

/// `splat(k)` for a constant `k` is the constant vector with `k` in every lane.
fn splat_const(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Vec(VecOp::Splat(lanes))) = snap.op else {
        return smallvec![];
    };
    match egraph.get_constant(snap.children[0]) {
        Some((k, _)) => smallvec![vec_node(egraph, VecOp::Const(lanes.splat_bits(k)), &[])],
        None => smallvec![],
    }
}

/// `splat(k)` for a constant float `k` is the constant vector of its bits.
fn splat_float_const(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Vec(VecOp::SplatFloat(lanes))) = snap.op else {
        return smallvec![];
    };
    let scalar = egraph.find_immutable(snap.children[0]);
    let bits = egraph.class(scalar).nodes.iter().find_map(|n| match n.op {
        Op::Pure(PureOp::Fconst(bits, _)) => Some(bits),
        _ => None,
    });
    match bits {
        Some(bits) => {
            let every = lanes.lanes().splat_bits(bits as i64);
            smallvec![vec_node(egraph, VecOp::Const(every), &[])]
        }
        None => smallvec![],
    }
}

/// `x << n` in `lanes`, with the forms SSE2 has: a shift by an immediate for
/// words and wider, and `n` doublings for bytes, which have no shift.
fn shl_by(egraph: &mut EGraph, x: ClassId, lanes: Lanes, n: u32) -> ClassId {
    if n == 0 {
        return x;
    }
    if lanes == Lanes::I8x16 {
        let mut acc = x;
        for _ in 0..n {
            acc = vec_node(egraph, VecOp::Add(lanes), &[acc, acc]);
        }
        acc
    } else {
        vec_node(egraph, VecOp::Shl(lanes, n as u8), &[x])
    }
}

/// `x * k` for a constant `k` in every lane, as the sum of `x << b` for each
/// set bit `b` of `k`: SSE2 multiplies only 16-bit lanes, and a shift and an
/// add are one cycle each where `pmullw` is three. Both forms stay in the class
/// for 16-bit lanes and extraction weighs them.
fn mul_const(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Vec(VecOp::Mul(lanes))) = snap.op else {
        return smallvec![];
    };
    let (a, b) = (snap.children[0], snap.children[1]);
    let (x, k) = match (
        uniform_lane(egraph, b, lanes),
        uniform_lane(egraph, a, lanes),
    ) {
        (Some(k), _) => (a, k),
        (None, Some(k)) => (b, k),
        (None, None) => return smallvec![],
    };
    if k == 0 {
        return smallvec![const_like(egraph, x, 0)];
    }
    // `x * (2^n - 1) = (x << n) - x`, two operations however many bits are set. With every
    // bit of the lane set nothing is left of the shift, and it is `0 - x`.
    let n = k.trailing_ones();
    if n == lanes.lane_bits() {
        let zero = const_like(egraph, x, 0);
        return smallvec![vec_node(egraph, VecOp::Sub(lanes), &[zero, x])];
    }
    let mut terms = (0..lanes.lane_bits())
        .filter(|bit| k >> bit & 1 == 1)
        .map(|bit| shl_by(egraph, x, lanes, bit))
        .collect::<Vec<_>>()
        .into_iter();
    let first = terms.next().expect("k is non-zero");
    let sum = terms.fold(first, |acc, t| {
        vec_node(egraph, VecOp::Add(lanes), &[acc, t])
    });
    let mut equal = smallvec![sum];
    if k > 3 && k >> n == 0 {
        let shifted = shl_by(egraph, x, lanes, n);
        equal.push(vec_node(egraph, VecOp::Sub(lanes), &[shifted, x]));
    }
    equal
}

/// Moves constants outwards, where they meet:
///
/// - `(x + C) + D = x + (C + D)`
/// - `(x + C) * D = x * D + C * D`
///
/// Exact in every lane, since lanes wrap. Copies of a vector body differ by a constant
/// in their counter, and this leaves one `x * D` for all of them.
fn fold_offset(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let (lanes, is_mul) = match snap.op {
        Op::Pure(PureOp::Vec(VecOp::Add(lanes))) => (lanes, false),
        Op::Pure(PureOp::Vec(VecOp::Mul(lanes))) => (lanes, true),
        _ => return smallvec![],
    };
    let Some((sum, d)) = with_constant(egraph, &snap.children) else {
        return smallvec![];
    };
    let inner = egraph
        .class(egraph.unionfind.find_immutable(sum))
        .nodes
        .iter()
        .filter(|n| n.op == Op::Pure(PureOp::Vec(VecOp::Add(lanes))))
        .find_map(|n| with_constant(egraph, &n.children));
    let Some((x, c)) = inner else {
        return smallvec![];
    };
    if is_mul {
        let offset = lane_wise(lanes, c, d, u64::wrapping_mul);
        let offset = const_like(egraph, x, offset);
        let by = const_like(egraph, x, d);
        let product = vec_node(egraph, VecOp::Mul(lanes), &[x, by]);
        smallvec![vec_node(egraph, VecOp::Add(lanes), &[product, offset])]
    } else {
        let offset = lane_wise(lanes, c, d, u64::wrapping_add);
        let offset = const_like(egraph, x, offset);
        smallvec![vec_node(egraph, VecOp::Add(lanes), &[x, offset])]
    }
}

/// The operand that is not a constant, and the bits of the one that is.
fn with_constant(egraph: &EGraph, children: &[ClassId]) -> Option<(ClassId, u128)> {
    let bits = |i: usize| const_bits(egraph, children[i]);
    match (bits(0), bits(1)) {
        (None, Some(k)) => Some((children[0], k)),
        (Some(k), None) => Some((children[1], k)),
        _ => None,
    }
}

/// `f` of each lane of `a` and `b`, kept to the lane's width.
fn lane_wise(lanes: Lanes, a: u128, b: u128, f: fn(u64, u64) -> u64) -> u128 {
    let bits = lanes.lane_bits();
    let mask = u64::MAX >> (64 - bits);
    (0..lanes.count()).fold(0, |all, i| {
        let lane = |v: u128| (v >> (i * bits)) as u64 & mask;
        all | u128::from(f(lane(a), lane(b)) & mask) << (i * bits)
    })
}

/// `a * b` in 32-bit lanes, which SSE2 has no instruction for, from the
/// multiply it has: `pmuludq` gives the 64-bit products of lanes 0 and 2, so
/// once on the operands and once on them shifted down a dword gives every
/// product, and the low dwords are gathered (`pshufd 0x08` each, then
/// `punpckldq`). The low half of a product is the same signed or unsigned.
/// With a constant operand the shifts-and-adds form stays in the class too,
/// and extraction weighs the two.
fn mul_dwords(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Vec(VecOp::Mul(Lanes::I32x4))) = snap.op else {
        return smallvec![];
    };
    let (a, b) = (snap.children[0], snap.children[1]);
    let even = vec_node(egraph, VecOp::MulEvenU32, &[a, b]);
    let a_odd = vec_node(egraph, VecOp::Shr(Lanes::I64x2, 32), &[a]);
    let b_odd = vec_node(egraph, VecOp::Shr(Lanes::I64x2, 32), &[b]);
    let odd = vec_node(egraph, VecOp::MulEvenU32, &[a_odd, b_odd]);
    let even = vec_node(egraph, VecOp::Shuffle32(0x08), &[even]);
    let odd = vec_node(egraph, VecOp::Shuffle32(0x08), &[odd]);
    smallvec![vec_node(
        egraph,
        VecOp::InterleaveLow(Lanes::I32x4),
        &[even, odd]
    )]
}

/// `x ^ (x & m)` is `!m & x`, one instruction: a lane-wise choice whose value is
/// zero where the mask is set.
fn and_not(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::Vec(VecOp::Xor)) {
        return smallvec![];
    }
    let [a, b] = [snap.children[0], snap.children[1]].map(|c| egraph.find_immutable(c));
    let mask = [(a, b), (b, a)].into_iter().find_map(|(x, masked)| {
        egraph.class(masked).nodes.iter().find_map(|n| {
            if n.op != Op::Pure(PureOp::Vec(VecOp::And)) {
                return None;
            }
            let [p, q] = [n.children[0], n.children[1]].map(|c| egraph.find_immutable(c));
            if p == x {
                Some((q, x))
            } else {
                (q == x).then_some((p, x))
            }
        })
    });
    match mask {
        Some((m, x)) => smallvec![vec_node(egraph, VecOp::AndNot, &[m, x])],
        None => smallvec![],
    }
}

/// The two operands of each `op` in `class`.
fn pairs_of(egraph: &EGraph, class: ClassId, op: VecOp) -> Vec<[ClassId; 2]> {
    let nodes = &egraph.class(egraph.find_immutable(class)).nodes;
    let op = Op::Pure(PureOp::Vec(op));
    let of_op = nodes.iter().filter(|n| n.op == op);
    of_op
        .map(|n| [n.children[0], n.children[1]].map(|c| egraph.find_immutable(c)))
        .collect()
}

/// `no ^ ((yes ^ no) & (a > b))`, the lane-wise choice of the vectorizer, where `yes` and
/// `no` are `a` and `b`: their maximum, or the other way round their minimum. An unsigned
/// comparison is a signed one of both with their top bits flipped.
fn extreme(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::Vec(VecOp::Xor)) {
        return smallvec![];
    }
    let [l, r] = [snap.children[0], snap.children[1]].map(|c| egraph.find_immutable(c));
    let either_way = |[p, q]: [ClassId; 2]| [(p, q), (q, p)];
    for (no, flips) in [(l, r), (r, l)] {
        let masked = pairs_of(egraph, flips, VecOp::And);
        for (differ, mask) in masked.into_iter().flat_map(either_way) {
            let sides = pairs_of(egraph, differ, VecOp::Xor);
            let yes = sides
                .into_iter()
                .flat_map(either_way)
                .find_map(|(p, q)| (q == no).then_some(p));
            let Some(yes) = yes else { continue };
            if let Some((which, lanes)) = extreme_chosen_by(egraph, mask, yes, no) {
                return smallvec![vec_node(egraph, VecOp::Extreme(which, lanes), &[yes, no])];
            }
        }
    }
    smallvec![]
}

/// Which extreme of `yes` and `no` it is to take `yes` where `mask` is ones, if it is one that
/// the processor has.
fn extreme_chosen_by(
    egraph: &EGraph,
    mask: ClassId,
    yes: ClassId,
    no: ClassId,
) -> Option<(IntExtreme, Lanes)> {
    [Lanes::I8x16, Lanes::I16x8, Lanes::I32x4]
        .into_iter()
        .find_map(|lanes| {
            let top = lanes.splat_bits(1 << (lanes.lane_bits() - 1));
            let is_flipped = |flipped: ClassId, of: ClassId| {
                let constants = const_bits(egraph, flipped).zip(const_bits(egraph, of));
                constants.is_some_and(|(f, v)| f == v ^ top)
                    || pairs_of(egraph, flipped, VecOp::Xor)
                        .into_iter()
                        .any(|[p, q]| {
                            p == of && const_bits(egraph, q) == Some(top)
                                || q == of && const_bits(egraph, p) == Some(top)
                        })
            };
            pairs_of(egraph, mask, VecOp::Gt(lanes))
                .into_iter()
                .find_map(|[more, less]| {
                    let (is_max, is_signed) = if [more, less] == [yes, no] {
                        (true, true)
                    } else if [more, less] == [no, yes] {
                        (false, true)
                    } else if is_flipped(more, yes) && is_flipped(less, no) {
                        (true, false)
                    } else if is_flipped(more, no) && is_flipped(less, yes) {
                        (false, false)
                    } else {
                        return None;
                    };
                    let which = IntExtreme { is_max, is_signed };
                    let has_it = egraph.features.sse41 || which.is_in_sse2(lanes);
                    has_it.then_some((which, lanes))
                })
        })
}

/// A byte shift, which SSE2 lacks, as the word shift that moves the same bits
/// and a mask clearing what crossed from the neighbouring byte.
fn byte_shift(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let (wide, keep) = match snap.op {
        Op::Pure(PureOp::Vec(VecOp::Shl(Lanes::I8x16, n))) if n < 8 => {
            (VecOp::Shl(Lanes::I16x8, n), 0xFFu8 << n)
        }
        Op::Pure(PureOp::Vec(VecOp::Shr(Lanes::I8x16, n))) if n < 8 => {
            (VecOp::Shr(Lanes::I16x8, n), 0xFFu8 >> n)
        }
        _ => return smallvec![],
    };
    let shifted = vec_node(egraph, wide, &[snap.children[0]]);
    let keep = Lanes::I8x16.splat_bits(i64::from(keep));
    let mask = const_like(egraph, snap.children[0], keep);
    smallvec![vec_node(egraph, VecOp::And, &[shifted, mask])]
}

/// Instruction selection for a pure vector op: the SSE2 instruction, or for a
/// splat the short chain that builds one.
pub(crate) fn isel(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::Vec(ref v)) = snap.op else {
        return smallvec![];
    };
    let c = &snap.children;
    let one = |op| Some((op, 1usize));
    let two = |op| Some((op, 2usize));
    let direct = match *v {
        VecOp::Const(bits) => Some((SseOp::Const(bits), 0)),
        VecOp::Add(l) => two(SseOp::Padd(l)),
        VecOp::Sub(l) => two(SseOp::Psub(l)),
        VecOp::Mul(Lanes::I16x8) => two(SseOp::Pmullw),
        VecOp::And => two(SseOp::Pand),
        VecOp::Or => two(SseOp::Por),
        VecOp::Xor => two(SseOp::Pxor),
        VecOp::Shl(l, n) if l != Lanes::I8x16 => one(SseOp::PsllI(l, n)),
        VecOp::Shr(l, n) if l != Lanes::I8x16 => one(SseOp::PsrlI(l, n)),
        VecOp::Sar(l @ (Lanes::I16x8 | Lanes::I32x4), n) => one(SseOp::PsraI(l, n)),
        VecOp::Shuffle32(imm) => one(SseOp::Pshufd(imm)),
        // `0x88` picks lanes 0 and 2 of each operand, `0xDD` lanes 1 and 3.
        VecOp::Evens(Lanes::I32x4) => two(SseOp::Shufps(0x88)),
        VecOp::Odds(Lanes::I32x4) => two(SseOp::Shufps(0xDD)),
        VecOp::Evens(Lanes::I64x2) => two(SseOp::Punpckl(Lanes::I64x2)),
        VecOp::Odds(Lanes::I64x2) => two(SseOp::Punpckh(Lanes::I64x2)),
        VecOp::InterleaveLow(l) => two(SseOp::Punpckl(l)),
        VecOp::InterleaveHigh(l) => two(SseOp::Punpckh(l)),
        VecOp::Pack(l @ (Lanes::I16x8 | Lanes::I32x4)) => two(SseOp::Pack(l)),
        VecOp::MulEvenU32 => two(SseOp::Pmuludq),
        VecOp::Mul(Lanes::I32x4) if egraph.features.sse41 => two(SseOp::Pmulld),
        VecOp::Extreme(which, l) => two(SseOp::Extreme(which, l)),
        VecOp::Twice => match const_bits(egraph, c[0]) {
            Some(bits) => Some((SseOp::TwiceConst(bits), 0)),
            None => {
                let twice = sse_node(egraph, SseOp::Twice, &c[..1]);
                let spread = broadcast(egraph, c[0]);
                return iter::once(twice).chain(spread).collect();
            }
        },
        VecOp::Join => two(SseOp::Join),
        VecOp::LowHalf => one(SseOp::LowHalf),
        VecOp::HighHalf => one(SseOp::HighHalf),
        VecOp::AndNot => two(SseOp::Pandn),
        VecOp::Eq(l) if l != Lanes::I64x2 => two(SseOp::Pcmpeq(l)),
        VecOp::Gt(l) if l != Lanes::I64x2 => two(SseOp::Pcmpgt(l)),
        // A scalar float is lane 0 of its register.
        VecOp::SplatFloat(FloatLanes::F32x4) => one(SseOp::Pshufd(0)),
        // `0x44` is the low half twice, and does not need the operand's register.
        VecOp::SplatFloat(FloatLanes::F64x2) => one(SseOp::Pshufd(0x44)),
        VecOp::Float(op, l) => two(SseOp::Float(op, l)),
        VecOp::FloatCmp(cmp, l) => two(SseOp::FloatCmp(cmp, l)),
        VecOp::IntsToFloats(l) => one(SseOp::IntsToFloats(l)),
        VecOp::Extract0(l) => one(SseOp::ToGpr(l)),
        VecOp::Insert0(l @ (Lanes::I32x4 | Lanes::I64x2)) => one(SseOp::FromGpr(l)),
        _ => None,
    };
    if let Some((op, arity)) = direct {
        return smallvec![sse_node(egraph, op, &c[..arity])];
    }
    match *v {
        VecOp::SumBytes => {
            let zero = const_like(egraph, c[0], 0);
            smallvec![sse_node(egraph, SseOp::Psadbw, &[c[0], zero])]
        }
        VecOp::SumWordPairs => {
            let ones = const_like(egraph, c[0], Lanes::I16x8.splat_bits(1));
            smallvec![sse_node(egraph, SseOp::Pmaddwd, &[c[0], ones])]
        }
        VecOp::Splat(lanes) => smallvec![splat(egraph, lanes, c[0])],
        // A multiply SSE2 has no instruction for, or a shift it lacks: no
        // machine form here. The algebraic rules above give the ones with a
        // constant operand another form; anything else is left without one,
        // and the vectorizer does not build it.
        _ => smallvec![],
    }
}

/// Both halves of a vector that is one scalar in every lane, spread from lane 0 at once.
fn broadcast(egraph: &mut EGraph, half: ClassId) -> Option<ClassId> {
    let (lanes, scalar, in_gpr) = egraph.class(half).nodes.iter().find_map(|n| match n.op {
        Op::Pure(PureOp::Vec(VecOp::Splat(lanes))) => Some((lanes, n.children[0], true)),
        Op::Pure(PureOp::Vec(VecOp::SplatFloat(lanes))) => {
            Some((lanes.lanes(), n.children[0], false))
        }
        _ => None,
    })?;
    let lane = if in_gpr {
        lane_from_gpr(egraph, lanes, scalar)
    } else {
        scalar
    };
    Some(sse_node(egraph, SseOp::Broadcast(lanes), &[lane]))
}

/// `scalar` in lane 0, with `movd` or `movq`.
fn lane_from_gpr(egraph: &mut EGraph, lanes: Lanes, scalar: ClassId) -> ClassId {
    let into = if lanes == Lanes::I64x2 {
        Lanes::I64x2
    } else {
        Lanes::I32x4
    };
    sse_node(egraph, SseOp::FromGpr(into), &[scalar])
}

/// `scalar` in every lane: into lane 0 with `movd`/`movq`, then doubled out by
/// unpacking with itself until a dword or qword holds copies, then `pshufd`
/// across the four dwords.
fn splat(egraph: &mut EGraph, lanes: Lanes, scalar: ClassId) -> ClassId {
    let mut v = lane_from_gpr(egraph, lanes, scalar);
    let unpacks: &[Lanes] = match lanes {
        Lanes::I8x16 => &[Lanes::I8x16, Lanes::I16x8],
        Lanes::I16x8 => &[Lanes::I16x8],
        Lanes::I32x4 => &[],
        Lanes::I64x2 => &[Lanes::I64x2],
    };
    for &u in unpacks {
        v = sse_node(egraph, SseOp::Punpckl(u), &[v, v]);
    }
    if lanes == Lanes::I64x2 {
        v
    } else {
        sse_node(egraph, SseOp::Pshufd(0), &[v])
    }
}
