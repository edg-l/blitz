//! How far a value moves in one round of a loop, as an expression.
//!
//! `b[k * n + j]` advances by `sext(n) * 4`: a value the loop does not change, but not
//! a constant either. [`step_of`] differentiates the expression at each type's own
//! width, so the step of a 32-bit index is the wrapped 32-bit product, extended where
//! the index is.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::compile::indvar::{InductionVar, is_invariant, single_node};
use crate::egraph::EGraph;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

/// What a value gains each round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// A constant, sign-extended from the value's type.
    Const(i64),
    /// A loop-invariant class of the value's type.
    Value(ClassId),
}

impl Step {
    /// The step as a class of type `ty`.
    pub(super) fn class(self, egraph: &mut EGraph, ty: &Type) -> ClassId {
        match self {
            Step::Const(k) => egraph.add_op(PureOp::Iconst(k, ty.clone()), &[]),
            Step::Value(c) => c,
        }
    }
}

/// What a loop leaves alone: the analysis behind [`is_invariant`] with its memo.
pub(super) struct Invariants<'a> {
    pub param_steps: &'a BTreeMap<ClassId, i64>,
    pub loop_defined: &'a BTreeSet<ClassId>,
    pub cache: &'a mut HashMap<ClassId, bool>,
}

impl Invariants<'_> {
    pub(super) fn holds(&mut self, egraph: &EGraph, c: ClassId) -> bool {
        is_invariant(egraph, c, self.param_steps, self.loop_defined, self.cache)
    }
}

/// The step of `c` in the counter `iv`, or `None` when it is not the same every
/// round or `c` is built from something this does not follow.
///
/// Exact in wrapping arithmetic except through a sign extension, whose operand may
/// wrap between two rounds.
pub(super) fn step_of(
    egraph: &mut EGraph,
    c: ClassId,
    iv: &InductionVar,
    invariants: &mut Invariants,
) -> Option<Step> {
    let c = egraph.unionfind.find_immutable(c);
    if c == iv.class {
        return Some(Step::Const(iv.step));
    }
    if invariants.holds(egraph, c) {
        return Some(Step::Const(0));
    }
    let ty = egraph.class(c).ty.clone();
    let node = single_node(egraph, c)?.clone();
    let Op::Pure(op) = node.op else {
        return None;
    };
    match op {
        PureOp::Add | PureOp::Sub => {
            let a = step_of(egraph, node.children[0], iv, invariants)?;
            let b = step_of(egraph, node.children[1], iv, invariants)?;
            Some(match (&op, a, b) {
                (_, a, Step::Const(0)) => a,
                (PureOp::Add, Step::Const(0), b) => b,
                (PureOp::Add, Step::Const(a), Step::Const(b)) => {
                    Step::Const(wrapped(a.wrapping_add(b), &ty))
                }
                (_, Step::Const(a), Step::Const(b)) => Step::Const(wrapped(a.wrapping_sub(b), &ty)),
                (_, a, b) => {
                    let operands = [a.class(egraph, &ty), b.class(egraph, &ty)];
                    Step::Value(egraph.add_op(op, &operands))
                }
            })
        }
        PureOp::Mul => {
            let (moving, factor) = if invariants.holds(egraph, node.children[1]) {
                (node.children[0], node.children[1])
            } else if invariants.holds(egraph, node.children[0]) {
                (node.children[1], node.children[0])
            } else {
                return None;
            };
            let step = step_of(egraph, moving, iv, invariants)?;
            let constant = egraph.get_constant(factor).map(|(k, _)| k);
            Some(match (step, constant) {
                (Step::Const(0), _) => step,
                (Step::Const(s), Some(k)) => Step::Const(wrapped(s.wrapping_mul(k), &ty)),
                (Step::Const(1), None) => Step::Value(egraph.unionfind.find_immutable(factor)),
                (step, _) => {
                    let step = step.class(egraph, &ty);
                    Step::Value(egraph.add_op(PureOp::Mul, &[step, factor]))
                }
            })
        }
        PureOp::Shl => {
            let (k, _) = egraph.get_constant(node.children[1])?;
            if !(0..i64::from(ty.bit_width())).contains(&k) {
                return None;
            }
            Some(match step_of(egraph, node.children[0], iv, invariants)? {
                Step::Const(s) => Step::Const(wrapped(s.wrapping_shl(k as u32), &ty)),
                Step::Value(v) => Step::Value(egraph.add_op(PureOp::Shl, &[v, node.children[1]])),
            })
        }
        PureOp::Sext(_) => Some(match step_of(egraph, node.children[0], iv, invariants)? {
            Step::Const(s) => Step::Const(s),
            Step::Value(v) => Step::Value(egraph.add_op(op, &[v])),
        }),
        _ => None,
    }
}

/// `k` as an `Iconst` of type `ty` holds it: sign-extended from the type's width.
fn wrapped(k: i64, ty: &Type) -> i64 {
    let unused = 64 - ty.bit_width();
    (k << unused) >> unused
}
