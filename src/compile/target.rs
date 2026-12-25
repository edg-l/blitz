//! Fits a function to the processor it is compiled for.

use crate::egraph::EGraph;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;
use crate::x86::features::CpuFeatures;

/// Tells `func`'s graph what the processor has, and writes out the operations it has no
/// instruction for.
///
/// This is done before every other pass, so that a loop over one is vectorized as the
/// arithmetic it is.
pub(super) fn fit(func: &mut Function, features: CpuFeatures) {
    if let Some(egraph) = func.egraph.as_mut() {
        egraph.features = features;
        if !features.popcnt {
            expand_counts(egraph);
        }
    }
}

/// Replaces each count of set bits with arithmetic.
fn expand_counts(egraph: &mut EGraph) {
    let is_count = |op: &Op| *op == Op::Pure(PureOp::CountOnes);
    let counts: Vec<(ClassId, ClassId)> = egraph
        .classes
        .iter()
        .flat_map(|class| class.nodes.iter().map(move |node| (class.id, node)))
        .filter(|(_, node)| is_count(&node.op))
        .map(|(class, node)| (class, node.children[0]))
        .collect();
    if counts.is_empty() {
        return;
    }
    for (class, of) in counts {
        egraph.line = egraph.class(class).line;
        let sum = count_ones(egraph, of);
        let class = egraph.merge(class, sum);
        egraph.classes[class.0 as usize]
            .nodes
            .retain(|node| !is_count(&node.op));
    }
    egraph.memo.retain(|node, _| !is_count(&node.op));
    egraph.rebuild();
}

/// Counts the bits set in `value` as pairs, then nibbles, then bytes in place, and adds the
/// bytes with a multiply.
fn count_ones(g: &mut EGraph, value: ClassId) -> ClassId {
    let ty = g.class(g.find_immutable(value)).ty.clone();
    let every = |g: &mut EGraph, byte: u8| {
        let repeated = match ty {
            Type::I32 => i64::from(i32::from_ne_bytes([byte; 4])),
            _ => i64::from_ne_bytes([byte; 8]),
        };
        g.add_op(PureOp::Iconst(repeated, ty.clone()), &[])
    };
    let down = |g: &mut EGraph, x, by| {
        let by = g.add_op(PureOp::Iconst(by, ty.clone()), &[]);
        g.add_op(PureOp::Shr, &[x, by])
    };

    let half = down(g, value, 1);
    let odd = every(g, 0x55);
    let high = g.add_op(PureOp::And, &[half, odd]);
    let pairs = g.add_op(PureOp::Sub, &[value, high]);

    let two_of_four = every(g, 0x33);
    let low = g.add_op(PureOp::And, &[pairs, two_of_four]);
    let high = down(g, pairs, 2);
    let high = g.add_op(PureOp::And, &[high, two_of_four]);
    let nibbles = g.add_op(PureOp::Add, &[low, high]);

    let high = down(g, nibbles, 4);
    let both = g.add_op(PureOp::Add, &[nibbles, high]);
    let low_nibble = every(g, 0x0f);
    let bytes = g.add_op(PureOp::And, &[both, low_nibble]);

    let ones = every(g, 0x01);
    let sum = g.add_op(PureOp::Mul, &[bytes, ones]);
    down(g, sum, i64::from(ty.bit_width()) - 8)
}
