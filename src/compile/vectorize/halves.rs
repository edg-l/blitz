//! 64-bit floats beside 32-bit lanes.
//!
//! `out[i] = (double)(a[i] + i)` computes in 32-bit lanes and stores 64-bit ones. A vector
//! of the first covers four iterations, so the second takes two vectors for them, the low
//! half of the lanes and the high half ([`VecPair`]). `cvtdq2pd` turns the two low integer
//! lanes of a vector into the two floats of one.

use crate::egraph::EGraph;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{FloatLanes, FloatOp, Lanes, VecOp};

use crate::compile::indvar::single_node;

use super::flatten::Joins;
use super::translate::Translator;
use super::widen::VecPair;

/// Whether an element of type `ty` takes a pair of vectors where the loop is said over
/// `lanes`.
pub(super) fn takes_a_pair(ty: &Type, lanes: Lanes) -> bool {
    lanes == Lanes::I32x4 && *ty == Type::F64
}

/// The signed 32-bit integer `c` is a conversion of, perhaps extended to 64 bits on the way.
fn converted_from(egraph: &EGraph, joins: &Joins, c: ClassId) -> Option<ClassId> {
    let node = single_node(egraph, c)?;
    let Op::Pure(PureOp::IntToFloat(_)) = node.op else {
        return None;
    };
    let from = joins.resolve(egraph, node.children[0]);
    if egraph.class(from).ty == Type::I32 {
        return Some(from);
    }
    let node = single_node(egraph, from)?;
    let signed = matches!(node.op, Op::Pure(PureOp::Sext(_)));
    let narrow = joins.resolve(egraph, node.children[0]);
    (signed && egraph.class(narrow).ty == Type::I32).then_some(narrow)
}

/// The operation in lanes of 64-bit floats, for one that takes two of them.
fn arithmetic(op: &Op) -> Option<FloatOp> {
    match op {
        Op::Pure(PureOp::Fadd) => Some(FloatOp::Add),
        Op::Pure(PureOp::Fsub) => Some(FloatOp::Sub),
        Op::Pure(PureOp::Fmul) => Some(FloatOp::Mul),
        Op::Pure(PureOp::Fdiv) => Some(FloatOp::Div),
        _ => None,
    }
}

/// Whether a 64-bit float is computed from a 32-bit integer the loop changes, which lanes
/// of 64 bits do not hold. `varies` says what the loop changes.
pub(super) fn converts(
    egraph: &EGraph,
    joins: &Joins,
    value: ClassId,
    varies: &mut dyn FnMut(ClassId) -> bool,
) -> bool {
    let mut seen = Vec::new();
    let mut open = vec![value];
    while let Some(c) = open.pop() {
        let c = joins.resolve(egraph, c);
        if seen.contains(&c) || egraph.class(c).ty != Type::F64 || !varies(c) {
            continue;
        }
        seen.push(c);
        if converted_from(egraph, joins, c).is_some() {
            return true;
        }
        if let Some(node) = single_node(egraph, c)
            && arithmetic(&node.op).is_some()
        {
            open.extend_from_slice(&node.children);
        }
    }
    false
}

impl Translator<'_> {
    /// The lanes of `c`, a conversion from a 32-bit integer, before it.
    pub(super) fn before_conversion(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let from = converted_from(egraph, self.joins, c)?;
        let lanes = self.of(egraph, from)?;
        self.converted = true;
        Some(lanes)
    }

    /// The 64-bit floats `c` is in the iterations one vector of 32-bit lanes covers.
    pub(super) fn float_pair(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<VecPair> {
        let c = self.joins.resolve(egraph, c);
        if let Some(&done) = self.float_pairs.get(&c) {
            return done;
        }
        let result = self.translate_float_pair(egraph, c);
        self.float_pairs.insert(c, result);
        result
    }

    fn translate_float_pair(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<VecPair> {
        if !takes_a_pair(&egraph.class(c).ty, self.lanes) {
            return None;
        }
        if let Some(&(group, _)) = self.loads.get(&c) {
            let loaded = self.whole_vectors(egraph, group, 2)?;
            return Some([loaded[0], loaded[1]]);
        }
        if self.same_in_every_lane(egraph, c) {
            let scalar = self.scalar(egraph, c)?;
            let splat = VecOp::SplatFloat(FloatLanes::F64x2);
            return Some([Self::vec(egraph, splat, &[scalar]); 2]);
        }
        if let Some(low) = self.before_conversion(egraph, c) {
            // Lanes 2 and 3, moved to where the conversion reads.
            let high = Self::vec(egraph, VecOp::Shuffle32(0xEE), &[low]);
            let convert = VecOp::IntsToFloats(FloatLanes::F64x2);
            return Some([low, high].map(|v| Self::vec(egraph, convert.clone(), &[v])));
        }
        let node = single_node(egraph, c)?.clone();
        let op = VecOp::Float(arithmetic(&node.op)?, FloatLanes::F64x2);
        let a = self.float_pair(egraph, node.children[0])?;
        let b = self.float_pair(egraph, node.children[1])?;
        Some([0, 1].map(|half| Self::vec(egraph, op.clone(), &[a[half], b[half]])))
    }
}
