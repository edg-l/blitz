//! Reductions: a header parameter the loop only combines into, accumulated in
//! lanes and folded once on the way out.

use std::cell::Cell;
use std::collections::BTreeSet;

use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use crate::compile::indvar::{header_arg, induction_vars, single_node};
use crate::compile::licm::LoopInfo;

use super::flatten::Joins;
use super::translate::{Translator, blend, compare_lanes};

/// A header parameter the loop only combines into: `p = p op g` on the back
/// edge, with `op` associative and commutative and `g` not reading `p`. Lanes
/// of `g` can then be combined into a vector of partial results, folded once
/// at the end, in whatever order the lanes give.
pub(super) struct Reduction {
    pub(super) param_idx: usize,
    pub(super) ty: Type,
    pub(super) combine: Combine,
    /// `g`, as the operands the step combines into `p`.
    pub(super) terms: Vec<Term>,
    /// The constant each step's result is masked with, `p = (p op g) & mask`:
    /// for a sum, all ones below some bit, which makes it a sum modulo a power
    /// of two. Applied once, to the folded total.
    pub(super) mask: Option<ClassId>,
    pub(super) kind: ReductionKind,
    /// The header parameter that holds the counter of the step that last changed the total,
    /// in a loop that also asks where its largest is.
    pub(super) position: Option<usize>,
}

/// One operand a reduction's step combines into `p`, and whether a sum
/// subtracts it.
#[derive(Clone, Copy)]
pub(super) struct Term {
    pub(super) class: ClassId,
    pub(super) negated: bool,
}

/// The operation a reduction combines with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Combine {
    Add,
    And,
    Or,
    Xor,
    /// `a cc b ? a : b`, with `cc` one of the four strict orders: the largest or the
    /// smallest, signed or not.
    Pick(CondCode),
}

impl Combine {
    /// The operation of `node` and the two values it combines.
    fn of(egraph: &EGraph, joins: &Joins, node: &ENode) -> Option<(Self, [ClassId; 2])> {
        let combine = match node.op {
            Op::Pure(PureOp::Add) => Combine::Add,
            Op::Pure(PureOp::And) => Combine::And,
            Op::Pure(PureOp::Or) => Combine::Or,
            Op::Pure(PureOp::Xor) => Combine::Xor,
            Op::Pure(PureOp::Select(cc)) => return pick_of(egraph, joins, cc, &node.children),
            _ => return None,
        };
        Some((combine, [node.children[0], node.children[1]]))
    }

    /// The value of type `ty` that combining leaves the other operand alone with, which
    /// every accumulator lane starts at. Sign-extended, as an `Iconst` holds it.
    pub(super) fn identity(self, ty: &Type) -> i64 {
        let lowest = -1i64 << (ty.bit_width() - 1);
        match self {
            Combine::Add | Combine::Or | Combine::Xor => 0,
            Combine::And => -1,
            Combine::Pick(CondCode::Sgt) => lowest,
            Combine::Pick(CondCode::Slt) => !lowest,
            Combine::Pick(CondCode::Ugt) => 0,
            Combine::Pick(CondCode::Ult) => -1,
            Combine::Pick(cc) => unreachable!("{cc:?} is no strict order"),
        }
    }

    /// `a` and `b` combined lane by lane.
    pub(super) fn in_lanes(
        self,
        egraph: &mut EGraph,
        lanes: Lanes,
        a: ClassId,
        b: ClassId,
    ) -> ClassId {
        let op = match self {
            Combine::Add => VecOp::Add(lanes),
            Combine::And => VecOp::And,
            Combine::Or => VecOp::Or,
            Combine::Xor => VecOp::Xor,
            Combine::Pick(cc) => {
                let (mask, holds) = compare_lanes(egraph, lanes, cc, a, b)
                    .expect("reductions_of admits only orders lanes have");
                let (yes, no) = if holds { (a, b) } else { (b, a) };
                return blend(egraph, mask, yes, no);
            }
        };
        Translator::vec(egraph, op, &[a, b])
    }

    /// The better of `a` and `b` lane by lane, each a value and its position, and `a` where
    /// they are equal. For [`Combine::Pick`].
    pub(super) fn with_positions(
        self,
        egraph: &mut EGraph,
        lanes: Lanes,
        a: (ClassId, ClassId),
        b: (ClassId, ClassId),
    ) -> (ClassId, ClassId) {
        let Combine::Pick(cc) = self else {
            unreachable!("{self:?} keeps no one value");
        };
        let (mask, holds) = compare_lanes(egraph, lanes, cc, b.0, a.0)
            .expect("reductions_of admits only orders lanes have");
        let (yes, no) = if holds { (b, a) } else { (a, b) };
        (
            blend(egraph, mask, yes.0, no.0),
            blend(egraph, mask, yes.1, no.1),
        )
    }

    /// `a` and `b` combined as scalars.
    pub(super) fn in_scalars(self, egraph: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        let op = match self {
            Combine::Add => PureOp::Add,
            Combine::And => PureOp::And,
            Combine::Or => PureOp::Or,
            Combine::Xor => PureOp::Xor,
            Combine::Pick(cc) => {
                let flags = egraph.add_op(PureOp::Icmp(cc), &[a, b]);
                return egraph.add_op(PureOp::Select(cc), &[flags, a, b]);
            }
        };
        egraph.add_op(op, &[a, b])
    }
}

/// A `Select` between the two values its own comparison orders, as the larger or the
/// smaller of them.
fn pick_of(
    egraph: &EGraph,
    joins: &Joins,
    cc: CondCode,
    children: &[ClassId],
) -> Option<(Combine, [ClassId; 2])> {
    let &[flags, yes, no] = children else {
        return None;
    };
    let test = single_node(egraph, flags)?;
    let (Op::Pure(PureOp::Icmp(_)), &[a, b]) = (&test.op, &test.children[..]) else {
        return None;
    };
    // Which of two equal values is picked makes no difference.
    let (strict, reversed) = match cc {
        CondCode::Sgt | CondCode::Sge => (CondCode::Sgt, CondCode::Slt),
        CondCode::Slt | CondCode::Sle => (CondCode::Slt, CondCode::Sgt),
        CondCode::Ugt | CondCode::Uge => (CondCode::Ugt, CondCode::Ult),
        CondCode::Ult | CondCode::Ule => (CondCode::Ult, CondCode::Ugt),
        _ => return None,
    };
    let [a, b, yes, no] = [a, b, yes, no].map(|c| joins.resolve(egraph, c));
    let cc = match (yes, no) {
        arms if arms == (a, b) => strict,
        arms if arms == (b, a) => reversed,
        _ => return None,
    };
    Some((Combine::Pick(cc), [yes, no]))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReductionKind {
    /// `g` in the accumulator's own width, combined lane by lane.
    Lanes(Lanes),
    /// A sum of `g`, a byte zero-extended to the accumulator, the
    /// `(int)bytes[i]` of a checksum: summed sixteen at a time by `psadbw`
    /// against zero, which leaves each half's total in a 64-bit lane and never
    /// widens a byte.
    Bytes,
    /// A sum of `g`, a 16-bit value sign-extended to a 32-bit accumulator:
    /// eight at a time by `pmaddwd` against ones, which sums each adjacent
    /// pair into a 32-bit lane.
    Words,
}

impl Reduction {
    /// How many elements one vector covers.
    pub(super) fn per_vector(&self) -> u32 {
        match self.kind {
            ReductionKind::Lanes(lanes) => lanes.count(),
            ReductionKind::Bytes => 16,
            ReductionKind::Words => 8,
        }
    }

    /// The lanes the accumulator vector is combined in.
    pub(super) fn acc_lanes(&self) -> Lanes {
        match self.kind {
            ReductionKind::Lanes(lanes) => lanes,
            ReductionKind::Bytes => Lanes::I64x2,
            ReductionKind::Words => Lanes::I32x4,
        }
    }
}

/// `c` as `p op g`: a tree of one operation holding `p` once, and for a sum
/// subtractions that do not subtract `p`, with `g` the other leaves. So
/// `(p + a) - b` is `p + a - b`, which `p = p + a - b` in a loop body is.
///
/// A `Select` between two such trees is one too: `c ? p + a : p - b` combines
/// `c ? a : -b` into `p`, and a side that leaves `p` alone combines the
/// operation's identity.
pub(super) fn step_of(
    egraph: &mut EGraph,
    joins: &Joins,
    p: ClassId,
    c: ClassId,
) -> Option<(Combine, Vec<Term>)> {
    let combine = combine_in(egraph, joins, p, c, 0)?;
    let ty = egraph.class(p).ty.clone();
    let chain = Chain {
        joins,
        p,
        ty,
        combine,
        visits: Cell::new(0),
    };
    let terms = chain.around(egraph, c)?;
    (!terms.is_empty()).then_some((combine, terms))
}

/// The operation at the root of `c`, or of the first arm that has one where `c`
/// is a choice.
fn combine_in(
    egraph: &EGraph,
    joins: &Joins,
    p: ClassId,
    c: ClassId,
    depth: u32,
) -> Option<Combine> {
    let c = joins.resolve(egraph, c);
    if c == p || depth == MAX_DEPTH {
        return None;
    }
    let node = single_node(egraph, c)?;
    if let Some((combine, _)) = Combine::of(egraph, joins, node) {
        return Some(combine);
    }
    match node.op {
        Op::Pure(PureOp::Select(_)) => [node.children[1], node.children[2]]
            .into_iter()
            .find_map(|arm| combine_in(egraph, joins, p, arm, depth + 1)),
        Op::Pure(PureOp::Sub) => Some(Combine::Add),
        _ => None,
    }
}

/// How many choices inside one another are looked through for a step's operation.
const MAX_DEPTH: u32 = 8;

/// How many values of a step's expression are looked at for `p`. Past it a value is a
/// term, and a `p` inside it refuses the loop.
const MAX_VISITS: u32 = 256;

/// The search for `p` in a step, and what is combined into it there.
struct Chain<'a> {
    joins: &'a Joins,
    p: ClassId,
    ty: Type,
    combine: Combine,
    visits: Cell<u32>,
}

impl Chain<'_> {
    /// The terms `c` combines into `p`, if it holds `p` exactly once and does
    /// not subtract it.
    fn around(&self, egraph: &mut EGraph, c: ClassId) -> Option<Vec<Term>> {
        let mut terms = Vec::new();
        let found = self.collect(egraph, c, false, &mut terms)?;
        (found == 1).then_some(terms)
    }

    /// Appends the leaves of `c` to `terms`. Returns how often it met `p`.
    fn collect(
        &self,
        egraph: &mut EGraph,
        c: ClassId,
        negated: bool,
        terms: &mut Vec<Term>,
    ) -> Option<u32> {
        self.visits.set(self.visits.get() + 1);
        let c = self.joins.resolve(egraph, c);
        if c == self.p {
            return (!negated).then_some(1);
        }
        if let Some(node) = single_node(egraph, c)
            .filter(|_| self.visits.get() < MAX_VISITS)
            .cloned()
        {
            let combined = match Combine::of(egraph, self.joins, &node) {
                Some((combine, sides)) if combine == self.combine => Some((false, sides)),
                _ if node.op == Op::Pure(PureOp::Sub) && self.combine == Combine::Add => {
                    Some((true, [node.children[0], node.children[1]]))
                }
                _ => None,
            };
            if let Some((subtracts, [a, b])) = combined {
                let left = self.collect(egraph, a, negated, terms)?;
                let right = self.collect(egraph, b, negated ^ subtracts, terms)?;
                return Some(left + right);
            }
            if let Op::Pure(PureOp::Select(cc)) = node.op
                && let Some(yes) = self.around(egraph, node.children[1])
                && let Some(no) = self.around(egraph, node.children[2])
            {
                if negated {
                    return None;
                }
                // `c ? p : p - a` subtracts `c ? 0 : a`.
                let subtracts = yes.iter().chain(&no).all(|t| t.negated);
                let [yes, no] = [yes, no].map(|mut side| {
                    for t in &mut side {
                        t.negated ^= subtracts;
                    }
                    self.total(egraph, &side)
                });
                terms.push(Term {
                    class: egraph.add_op(PureOp::Select(cc), &[node.children[0], yes, no]),
                    negated: subtracts,
                });
                return Some(1);
            }
        }
        terms.push(Term { class: c, negated });
        Some(0)
    }

    /// `terms` combined into one scalar value.
    fn total(&self, egraph: &mut EGraph, terms: &[Term]) -> ClassId {
        let identity = self.combine.identity(&self.ty);
        let identity = egraph.add_op(PureOp::Iconst(identity, self.ty.clone()), &[]);
        let mut total = None;
        for t in terms {
            total = Some(match (total, t.negated) {
                (None, false) => t.class,
                (acc, true) => egraph.add_op(PureOp::Sub, &[acc.unwrap_or(identity), t.class]),
                (Some(acc), false) => self.combine.in_scalars(egraph, acc, t.class),
            });
        }
        total.unwrap_or(identity)
    }
}

/// `c` as `(p op g) & mask` with `mask` a constant that commutes with
/// combining by `op`: any constant for a bitwise op, which works bit by bit, and
/// for a sum the low `k` bits, since the sum's low bits depend only on the
/// operands' low bits. A mask changes which of two values is larger, so none commutes
/// with [`Combine::Pick`].
pub(super) fn masked_step_of(
    egraph: &mut EGraph,
    joins: &Joins,
    p: ClassId,
    c: ClassId,
) -> Option<(Combine, Vec<Term>, ClassId)> {
    let c = joins.resolve(egraph, c);
    let node = single_node(egraph, c)?;
    if node.op != Op::Pure(PureOp::And) {
        return None;
    }
    let [a, b] = [node.children[0], node.children[1]].map(|k| egraph.unionfind.find_immutable(k));
    let (inner, mask, value) = match (egraph.get_constant(a), egraph.get_constant(b)) {
        (None, Some((v, _))) => (a, b, v),
        (Some((v, _)), None) => (b, a, v),
        _ => return None,
    };
    let (combine, terms) = step_of(egraph, joins, p, inner)?;
    let low_bits = value == -1 || (value > 0 && (value as u64 + 1).is_power_of_two());
    let commutes = match combine {
        Combine::Add => low_bits,
        Combine::And | Combine::Or | Combine::Xor => true,
        Combine::Pick(_) => false,
    };
    commutes.then_some((combine, terms, mask))
}

/// Whether the parameter `p` becomes the counter in the steps that change the total of `r`
/// and is left alone in the others, given what it is on the back edge.
///
/// `p` then has the first position of the largest value. A loop that also takes an equal
/// value has the last one, which the lanes do not keep.
fn is_position_of(
    egraph: &EGraph,
    joins: &Joins,
    counter: ClassId,
    (r, total): (&Reduction, ClassId),
    (p, back): (ClassId, ClassId),
) -> bool {
    let (Combine::Pick(order), &[value], Type::I32) = (r.combine, &r.terms[..], &r.ty) else {
        return false;
    };
    let choice = single_node(egraph, joins.resolve(egraph, back));
    let Some((&Op::Pure(PureOp::Select(cc)), &[flags, yes, no])) =
        choice.map(|n| (&n.op, &n.children[..]))
    else {
        return false;
    };
    let test = single_node(egraph, flags);
    let Some((Op::Pure(PureOp::Icmp(_)), &[a, b])) = test.map(|n| (&n.op, &n.children[..])) else {
        return false;
    };
    let [yes, no, a, b] = [yes, no, a, b].map(|c| joins.resolve(egraph, c));
    let moves = if (yes, no) == (counter, p) {
        cc
    } else if (yes, no) == (p, counter) {
        cc.negated()
    } else {
        return false;
    };
    let better = if (a, b) == (value.class, total) {
        Some(moves)
    } else if (a, b) == (total, value.class) {
        moves.swapped()
    } else {
        None
    };
    better == Some(order)
}

/// Every header parameter that is neither the counter nor carried unchanged,
/// as a reduction or the position of one, or why one is neither.
pub(super) fn reductions_of(
    func: &Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    joins: &Joins,
    counter: ClassId,
) -> Result<Vec<Reduction>, String> {
    let header = &func.blocks[loop_info.header_idx];
    let ivs: BTreeSet<usize> = induction_vars(func, egraph, loop_info)
        .into_iter()
        .map(|iv| iv.param_idx)
        .collect();
    let [latch] = loop_info.latches[..] else {
        return Err("more than one back edge".into());
    };
    let mut out: Vec<Reduction> = Vec::new();
    let mut others = Vec::new();
    for (param_idx, ty) in header.param_types.iter().enumerate() {
        if ivs.contains(&param_idx) {
            continue;
        }
        let lanes = Lanes::of(ty).ok_or("a reduction of a non-integer")?;
        let p = egraph
            .block_param_class(header.id, param_idx as u32)
            .ok_or("a header parameter with no class")?;
        let back = header_arg(func, latch, header.id, param_idx).ok_or("no back-edge value")?;
        let (combine, terms, mask) = if let Some((combine, terms)) = step_of(egraph, joins, p, back)
        {
            (combine, terms, None)
        } else if let Some((combine, terms, mask)) = masked_step_of(egraph, joins, p, back) {
            (combine, terms, Some(mask))
        } else {
            others.push((param_idx, p, back));
            continue;
        };
        if !matches!(lanes, Lanes::I32x4 | Lanes::I64x2) {
            return Err("a reduction narrower than 32 bits".into());
        }
        if matches!(combine, Combine::Pick(_)) && lanes != Lanes::I32x4 {
            return Err("a largest or smallest of 64-bit values, which SSE2 cannot compare".into());
        }
        // A sum of one narrower element is summed into wider lanes by the
        // instruction made for it, whatever the accumulator's width.
        let single = match terms[..] {
            [
                Term {
                    class,
                    negated: false,
                },
            ] => Some(class),
            _ => None,
        };
        let extended = single.and_then(|t| single_node(egraph, t)).and_then(|n| {
            let &[narrow] = &n.children[..] else {
                return None;
            };
            let from = egraph
                .class(egraph.unionfind.find_immutable(narrow))
                .ty
                .clone();
            match (&n.op, from) {
                (Op::Pure(PureOp::Zext(_)), Type::I8) => Some((narrow, ReductionKind::Bytes)),
                (Op::Pure(PureOp::Sext(_)), Type::I16) if lanes == Lanes::I32x4 => {
                    Some((narrow, ReductionKind::Words))
                }
                _ => None,
            }
        });
        let (terms, kind) = match extended {
            Some((narrow, kind)) if combine == Combine::Add => (
                vec![Term {
                    class: narrow,
                    negated: false,
                }],
                kind,
            ),
            _ => (terms, ReductionKind::Lanes(lanes)),
        };
        out.push(Reduction {
            param_idx,
            ty: ty.clone(),
            combine,
            terms,
            mask,
            kind,
            position: None,
        });
    }
    for (param_idx, p, back) in others {
        let of = out.iter_mut().find(|r| {
            let total = egraph.block_param_class(header.id, r.param_idx as u32);
            let is_position = |total| is_position_of(egraph, joins, counter, (r, total), (p, back));
            r.position.is_none() && total.is_some_and(is_position)
        });
        let Some(of) = of else {
            let back = joins.resolve(egraph, back);
            let op = single_node(egraph, back).map(|n| format!("{:?}", n.op));
            return Err(format!(
                "a recurrence by {}, which does not reassociate",
                op.as_deref().unwrap_or("more than one operation")
            ));
        };
        of.position = Some(param_idx);
    }
    Ok(out)
}

/// Every lane of `v` combined by `combine`, as a scalar of the lane type.
pub(super) fn horizontal(
    egraph: &mut EGraph,
    combine: Combine,
    lanes: Lanes,
    v: ClassId,
) -> ClassId {
    let all = combined_lanes(egraph, combine, lanes, v);
    Translator::vec(egraph, VecOp::Extract0(lanes), &[all])
}

/// The position of the best of `values`, whose positions are the lanes of `positions`: the
/// one the fewest steps from `start`, counting down if `down`. The steps are compared and
/// not the positions, which are in no order the lanes know where the counter wraps.
pub(super) fn first_position(
    egraph: &mut EGraph,
    r: &Reduction,
    (values, positions): (ClassId, ClassId),
    start: ClassId,
    down: bool,
) -> ClassId {
    let lanes = r.acc_lanes();
    let best = combined_lanes(egraph, r.combine, lanes, values);
    let found = Translator::vec(egraph, VecOp::Eq(lanes), &[values, best]);
    let from = Translator::vec(egraph, VecOp::Splat(lanes), &[start]);
    let ends = if down {
        [from, positions]
    } else {
        [positions, from]
    };
    let steps = Translator::vec(egraph, VecOp::Sub(lanes), &ends);
    let farthest = Translator::vec(egraph, VecOp::Const(lanes.splat_bits(-1)), &[]);
    let steps = blend(egraph, found, steps, farthest);
    let fewest = horizontal(egraph, Combine::Pick(CondCode::Ult), lanes, steps);
    let onward = if down { PureOp::Sub } else { PureOp::Add };
    egraph.add_op(onward, &[start, fewest])
}

/// Every lane of `v` combined by `combine`, in every lane: the high half folded onto the low
/// with a dword shuffle, then the lanes of each half onto each other.
fn combined_lanes(egraph: &mut EGraph, combine: Combine, lanes: Lanes, v: ClassId) -> ClassId {
    // `0x4E` swaps the two quadwords; `0xB1` swaps the dwords within each.
    let shuffles: &[u8] = match lanes {
        Lanes::I64x2 => &[0x4E],
        Lanes::I32x4 => &[0x4E, 0xB1],
        Lanes::I16x8 | Lanes::I8x16 => {
            unreachable!("reductions_of admits only 32- and 64-bit accumulators")
        }
    };
    let mut acc = v;
    for &imm in shuffles {
        let swapped = Translator::vec(egraph, VecOp::Shuffle32(imm), &[acc]);
        acc = combine.in_lanes(egraph, lanes, acc, swapped);
    }
    acc
}
