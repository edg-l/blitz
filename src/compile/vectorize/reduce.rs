//! Reductions: a header parameter the loop only combines into, accumulated in
//! lanes and folded once on the way out.

use std::collections::BTreeSet;

use crate::egraph::EGraph;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use crate::compile::indvar::{header_arg, induction_vars, single_node};
use crate::compile::licm::LoopInfo;

use super::translate::Translator;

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
}

impl Combine {
    pub(super) fn of(op: &Op) -> Option<Self> {
        match op {
            Op::Pure(PureOp::Add) => Some(Combine::Add),
            Op::Pure(PureOp::And) => Some(Combine::And),
            Op::Pure(PureOp::Or) => Some(Combine::Or),
            Op::Pure(PureOp::Xor) => Some(Combine::Xor),
            _ => None,
        }
    }

    /// The lane value combining leaves the other operand alone with, which
    /// every accumulator lane starts at.
    pub(super) fn identity(self) -> u128 {
        match self {
            Combine::And => u128::MAX,
            Combine::Add | Combine::Or | Combine::Xor => 0,
        }
    }

    pub(super) fn lanes(self, lanes: Lanes) -> VecOp {
        match self {
            Combine::Add => VecOp::Add(lanes),
            Combine::And => VecOp::And,
            Combine::Or => VecOp::Or,
            Combine::Xor => VecOp::Xor,
        }
    }

    pub(super) fn scalar(self) -> PureOp {
        match self {
            Combine::Add => PureOp::Add,
            Combine::And => PureOp::And,
            Combine::Or => PureOp::Or,
            Combine::Xor => PureOp::Xor,
        }
    }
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
pub(super) fn step_of(egraph: &EGraph, p: ClassId, c: ClassId) -> Option<(Combine, Vec<Term>)> {
    struct Chain<'a> {
        egraph: &'a EGraph,
        p: ClassId,
        combine: Combine,
        terms: Vec<Term>,
        found: u32,
    }
    impl Chain<'_> {
        fn collect(&mut self, c: ClassId, negated: bool, depth: u32) -> Option<()> {
            let c = self.egraph.unionfind.find_immutable(c);
            if c == self.p {
                self.found += 1;
                return (!negated).then_some(());
            }
            let node = single_node(self.egraph, c).filter(|_| depth < 8);
            let subtracts = match node.map(|n| &n.op) {
                Some(op) if Combine::of(op) == Some(self.combine) => Some(false),
                Some(Op::Pure(PureOp::Sub)) if self.combine == Combine::Add => Some(true),
                _ => None,
            };
            match (node, subtracts) {
                (Some(n), Some(subtracts)) => {
                    let [a, b] = [n.children[0], n.children[1]];
                    self.collect(a, negated, depth + 1)?;
                    self.collect(b, negated ^ subtracts, depth + 1)
                }
                _ => {
                    self.terms.push(Term { class: c, negated });
                    Some(())
                }
            }
        }
    }
    let node = single_node(egraph, c)?;
    let combine = match node.op {
        Op::Pure(PureOp::Sub) => Combine::Add,
        ref op => Combine::of(op)?,
    };
    let mut chain = Chain {
        egraph,
        p,
        combine,
        terms: Vec::new(),
        found: 0,
    };
    chain.collect(c, false, 0)?;
    (chain.found == 1 && !chain.terms.is_empty()).then_some((combine, chain.terms))
}

/// `c` as `(p op g) & mask` with `mask` a constant that commutes with
/// combining by `op`: any constant for a bitwise op, which works bit by bit, and
/// for a sum the low `k` bits, since the sum's low bits depend only on the
/// operands' low bits.
pub(super) fn masked_step_of(
    egraph: &EGraph,
    p: ClassId,
    c: ClassId,
) -> Option<(Combine, Vec<Term>, ClassId)> {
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
    let (combine, terms) = step_of(egraph, p, inner)?;
    let low_bits = value == -1 || (value > 0 && (value as u64 + 1).is_power_of_two());
    (combine != Combine::Add || low_bits).then_some((combine, terms, mask))
}

/// Every header parameter that is neither the counter nor carried unchanged,
/// as a reduction, or why one is not.
pub(super) fn reductions_of(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
) -> Result<Vec<Reduction>, String> {
    let header = &func.blocks[loop_info.header_idx];
    let ivs: BTreeSet<usize> = induction_vars(func, egraph, loop_info)
        .into_iter()
        .map(|iv| iv.param_idx)
        .collect();
    let [latch] = loop_info.latches[..] else {
        return Err("more than one back edge".into());
    };
    let mut out = Vec::new();
    for (param_idx, ty) in header.param_types.iter().enumerate() {
        if ivs.contains(&param_idx) {
            continue;
        }
        let p = egraph
            .block_param_class(header.id, param_idx as u32)
            .ok_or("a header parameter with no class")?;
        let back = header_arg(func, latch, header.id, param_idx).ok_or("no back-edge value")?;
        let (combine, terms, mask) =
            match (step_of(egraph, p, back), masked_step_of(egraph, p, back)) {
                (Some((combine, terms)), _) => (combine, terms, None),
                (None, Some((combine, terms, mask))) => (combine, terms, Some(mask)),
                (None, None) => {
                    let op = single_node(egraph, back).map(|n| format!("{:?}", n.op));
                    return Err(format!(
                        "a recurrence by {}, which does not reassociate",
                        op.as_deref().unwrap_or("more than one operation")
                    ));
                }
            };
        let lanes = Lanes::of(ty).ok_or("a reduction of a non-integer")?;
        if !matches!(lanes, Lanes::I32x4 | Lanes::I64x2) {
            return Err("a reduction narrower than 32 bits".into());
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
        });
    }
    Ok(out)
}

/// Every lane of `v` combined by `combine`, as a scalar of the lane type:
/// fold the high half onto the low with a dword shuffle, until one lane holds
/// it.
pub(super) fn horizontal(
    egraph: &mut EGraph,
    combine: Combine,
    lanes: Lanes,
    v: ClassId,
) -> ClassId {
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
        acc = Translator::vec(egraph, combine.lanes(lanes), &[acc, swapped]);
    }
    Translator::vec(egraph, VecOp::Extract0(lanes), &[acc])
}
