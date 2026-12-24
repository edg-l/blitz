//! 64-bit elements beside 32-bit lanes.
//!
//! `out[i] = (double)(a[i] + i)` computes in 32-bit lanes and stores 64-bit ones. A vector
//! of the first covers four iterations, so the second takes two vectors for them, the low
//! half of the lanes and the high half ([`VecPair`]). `cvtdq2pd` turns the two low integer
//! lanes of a vector into the two floats of one, and an integer is extended by interleaving
//! it with its high dword.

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
    lanes == Lanes::I32x4 && matches!(ty, Type::F64 | Type::I64)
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

/// The 32-bit integer the 64-bit one `c` extends, and whether by its sign.
fn extended_from(egraph: &EGraph, joins: &Joins, c: ClassId) -> Option<(ClassId, bool)> {
    let node = single_node(egraph, c)?;
    let signed = match node.op {
        Op::Pure(PureOp::Sext(Type::I64)) => true,
        Op::Pure(PureOp::Zext(Type::I64)) => false,
        _ => return None,
    };
    let from = joins.resolve(egraph, node.children[0]);
    (egraph.class(from).ty == Type::I32).then_some((from, signed))
}

/// The operation in lanes of 64 bits, for one that takes two of them.
fn arithmetic(op: &Op) -> Option<VecOp> {
    let float = |op| VecOp::Float(op, FloatLanes::F64x2);
    match op {
        Op::Pure(PureOp::Fadd) => Some(float(FloatOp::Add)),
        Op::Pure(PureOp::Fsub) => Some(float(FloatOp::Sub)),
        Op::Pure(PureOp::Fmul) => Some(float(FloatOp::Mul)),
        Op::Pure(PureOp::Fdiv) => Some(float(FloatOp::Div)),
        Op::Pure(PureOp::Add) => Some(VecOp::Add(Lanes::I64x2)),
        Op::Pure(PureOp::Sub) => Some(VecOp::Sub(Lanes::I64x2)),
        Op::Pure(PureOp::And) => Some(VecOp::And),
        Op::Pure(PureOp::Or) => Some(VecOp::Or),
        Op::Pure(PureOp::Xor) => Some(VecOp::Xor),
        _ => None,
    }
}

/// Whether a 64-bit value is computed from a 32-bit integer the loop changes, which lanes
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
        if seen.contains(&c) || !takes_a_pair(&egraph.class(c).ty, Lanes::I32x4) || !varies(c) {
            continue;
        }
        seen.push(c);
        if converted_from(egraph, joins, c).is_some() || extended_from(egraph, joins, c).is_some() {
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

    /// The 64-bit elements `c` is in the iterations one vector of 32-bit lanes covers.
    pub(super) fn pair_of(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<VecPair> {
        let c = self.joins.resolve(egraph, c);
        if let Some(&done) = self.pairs.get(&c) {
            return done;
        }
        let result = self.translate_pair(egraph, c);
        self.pairs.insert(c, result);
        result
    }

    fn translate_pair(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<VecPair> {
        if !takes_a_pair(&egraph.class(c).ty, self.lanes) {
            return None;
        }
        if let Some(&(group, _)) = self.loads.get(&c) {
            let loaded = self.whole_vectors(egraph, group, 2)?;
            return Some([loaded[0], loaded[1]]);
        }
        if let Some((k, Type::I64)) = egraph.get_constant(c) {
            let splat = VecOp::Const(Lanes::I64x2.splat_bits(k));
            return Some([Self::vec(egraph, splat, &[]); 2]);
        }
        if self.same_in_every_lane(egraph, c) {
            let scalar = self.scalar(egraph, c)?;
            let floats = FloatLanes::of(&egraph.class(c).ty);
            let splat = floats.map_or(VecOp::Splat(Lanes::I64x2), VecOp::SplatFloat);
            return Some([Self::vec(egraph, splat, &[scalar]); 2]);
        }
        if let Some(low) = self.before_conversion(egraph, c) {
            // Lanes 2 and 3, moved to where the conversion reads.
            let high = Self::vec(egraph, VecOp::Shuffle32(0xEE), &[low]);
            let convert = VecOp::IntsToFloats(FloatLanes::F64x2);
            return Some([low, high].map(|v| Self::vec(egraph, convert.clone(), &[v])));
        }
        if let Some((from, signed)) = extended_from(egraph, self.joins, c) {
            let low = self.of(egraph, from)?;
            let high = if signed {
                Self::vec(egraph, VecOp::Sar(Lanes::I32x4, 31), &[low])
            } else {
                Self::vec(egraph, VecOp::Const(0), &[])
            };
            let halves = [VecOp::InterleaveLow, VecOp::InterleaveHigh];
            return Some(halves.map(|op| Self::vec(egraph, op(Lanes::I32x4), &[low, high])));
        }
        let node = single_node(egraph, c)?.clone();
        let op = arithmetic(&node.op)?;
        let a = self.pair_of(egraph, node.children[0])?;
        let b = self.pair_of(egraph, node.children[1])?;
        Some([0, 1].map(|half| Self::vec(egraph, op.clone(), &[a[half], b[half]])))
    }
}
