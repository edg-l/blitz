//! Whether an inner loop's load may read what the nest around it stores, asked of
//! the addresses on entry to the nest.
//!
//! A nest run a vector of outer iterations at a time reads, for a later `j`, before
//! an earlier `j` has stored. The inner loop's load moves with both counters, so no
//! one distance from the store decides whether they meet, as it does in a flat loop
//! ([`crate::compile::dependence::OverlapCheck`]). What decides it is whether the
//! bytes the nest reads through one address and the bytes it writes through the
//! other are two ranges apart:
//!
//! ```text
//! b[k*n + j]  reads   [min over k of &b[k*n + first j], max over k of &b[k*n + last j])
//! c[i*n + j]  writes  [&c[i*n + first j], &c[i*n + last j])
//! ```
//!
//! An address that is linear in `k` has its least and greatest value at the first and
//! the last `k`, whichever way it moves, and `n` need not be known to say so. Both
//! ends are addresses the scalar nest reads itself if it reads any, so computing them
//! passes no end of an array that the program does not. Where a loop runs no
//! iteration its ends mean nothing, and either answer is right: nothing is read.

use crate::compile::indvar::single_node;
use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use super::splice::{Entry, constant};
use super::{Counter, End, Order};

/// The first and the last value a counter takes.
#[derive(Clone)]
pub(super) struct Span {
    counter: ClassId,
    ty: Type,
    first: End,
    /// The last value is this much past `limit`.
    limit: End,
    past_limit: i64,
}

impl Span {
    /// Returns the values of `counter`, or `None` for one that need not take the value
    /// next to its limit: it steps by more than one, or starts past a limit it stops on.
    pub(super) fn of(counter: &Counter) -> Option<Span> {
        if counter.step.abs() != 1 || counter.order == Order::NotEqual {
            return None;
        }
        Some(Span {
            counter: counter.class,
            ty: counter.ty.clone(),
            first: counter.init,
            limit: counter.limit,
            past_limit: if counter.inclusive { 0 } else { -counter.step },
        })
    }

    /// Whether `addr` is linear in the counter.
    pub(super) fn moves_linearly(&self, egraph: &EGraph, addr: ClassId) -> bool {
        is_linear_in(egraph, addr, self.counter)
    }

    /// Returns the first and the last value, computed on entry to the nest.
    fn ends(&self, egraph: &mut EGraph, entry: &Entry) -> Result<[ClassId; 2], String> {
        let first = entry.end(egraph, self.first, &self.ty)?;
        let last = match self.limit {
            End::Const(k) => constant(egraph, k + self.past_limit, &self.ty),
            End::Value(_) => {
                let limit = entry.end(egraph, self.limit, &self.ty)?;
                let by = constant(egraph, self.past_limit, &self.ty);
                egraph.add_op(PureOp::Add, &[limit, by])
            }
        };
        Ok([first, last])
    }
}

/// An address, over the outer counter and perhaps the inner one, and how many bytes
/// are read or written there.
#[derive(Clone)]
pub(super) struct Reach {
    pub(super) addr: ClassId,
    pub(super) bytes: i64,
}

/// A load of the inner loop and a store of the nest that must not meet.
pub(super) struct RangeCheck {
    pub(super) load: Reach,
    pub(super) store: Reach,
    pub(super) outer: Span,
    pub(super) inner: Span,
}

/// Whether `addr` is linear in `counter`, every other value in it held still.
fn is_linear_in(egraph: &EGraph, addr: ClassId, counter: ClassId) -> bool {
    degree(egraph, addr, counter, 0).is_some()
}

/// Returns 1 where `c` is linear in `counter` and 0 where it does not read it, or
/// `None` where it is neither.
fn degree(egraph: &EGraph, c: ClassId, counter: ClassId, depth: u32) -> Option<u8> {
    let c = egraph.unionfind.find_immutable(c);
    if c == counter {
        return Some(1);
    }
    if egraph.get_constant(c).is_some() {
        return Some(0);
    }
    // Deeper than any address.
    if depth > 16 {
        return None;
    }
    // A value with no operation behind it is some other parameter or a result.
    let Some(node) = single_node(egraph, c) else {
        return Some(0);
    };
    let of = |k: ClassId| degree(egraph, k, counter, depth + 1);
    let children = node.children.iter().filter(|&&k| k != ClassId::NONE);
    let degrees = children.map(|&k| of(k)).collect::<Option<Vec<u8>>>()?;
    match (&node.op, &degrees[..]) {
        (_, degrees) if degrees.iter().all(|&d| d == 0) => Some(0),
        (Op::Pure(PureOp::Add | PureOp::Sub), _) => Some(1),
        // Signed arithmetic in the program does not wrap, so the extension of a
        // linear value is linear. An unsigned one may, and is not taken.
        (Op::Pure(PureOp::Sext(_)), _) => Some(1),
        (Op::Pure(PureOp::Mul), [0, 1] | [1, 0]) => Some(1),
        (Op::Pure(PureOp::Shl), [1, 0]) => Some(1),
        _ => None,
    }
}

/// Returns `never` where the bytes `check`'s load reads over the whole nest and those
/// its store writes may meet, and `bound` where they are apart.
pub(super) fn unless_ranges_meet(
    egraph: &mut EGraph,
    check: &RangeCheck,
    entry: &Entry,
    never: ClassId,
    bound: ClassId,
) -> Result<ClassId, String> {
    let outer = check.outer.ends(egraph, entry)?;
    let inner = check.inner.ends(egraph, entry)?;
    // An address does not fall as the outer counter rises, which `groups_of` and a
    // uniform load both give.
    let mut load_ends = Vec::new();
    for (j, pick) in outer.into_iter().zip([CondCode::Ult, CondCode::Ugt]) {
        let mut at = |k| {
            let set = [(check.outer.counter, j), (check.inner.counter, k)];
            entry.value_with(egraph, check.load.addr, &set)
        };
        let (a, b) = (at(inner[0])?, at(inner[1])?);
        load_ends.push(if a == b {
            a
        } else {
            let flags = egraph.add_op(PureOp::Icmp(pick), &[a, b]);
            egraph.add_op(PureOp::Select(pick), &[flags, a, b])
        });
    }
    let mut store_ends = Vec::new();
    for j in outer {
        let set = [(check.outer.counter, j)];
        store_ends.push(entry.value_with(egraph, check.store.addr, &set)?);
    }
    // Apart where the last byte of one is below the first of the other.
    let mut above = |low: ClassId, high: ClassId, bytes: i64, otherwise: ClassId| {
        let past = constant(egraph, bytes, &Type::I64);
        let end = egraph.add_op(PureOp::Add, &[high, past]);
        let flags = egraph.add_op(PureOp::Icmp(CondCode::Uge), &[low, end]);
        egraph.add_op(PureOp::Select(CondCode::Uge), &[flags, bound, otherwise])
    };
    let load_above = above(load_ends[0], store_ends[1], check.store.bytes, never);
    Ok(above(
        store_ends[0],
        load_ends[1],
        check.load.bytes,
        load_above,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_is_linear_in_a_counter_times_a_value() {
        let mut eg = EGraph::new();
        let k = eg.add_op(PureOp::BlockParam(1, 0, Type::I64), &[]);
        let n = eg.add_op(PureOp::Param(0, Type::I64), &[]);
        let base = eg.add_op(PureOp::Param(1, Type::I64), &[]);
        let two = constant(&mut eg, 2, &Type::I64);
        let row = eg.add_op(PureOp::Mul, &[k, n]);
        let bytes = eg.add_op(PureOp::Shl, &[row, two]);
        let addr = eg.add_op(PureOp::Add, &[base, bytes]);
        assert!(is_linear_in(&eg, addr, k));
        assert!(is_linear_in(&eg, base, k));
        let square = eg.add_op(PureOp::Mul, &[k, k]);
        let masked = eg.add_op(PureOp::And, &[row, two]);
        for not in [square, masked] {
            let addr = eg.add_op(PureOp::Add, &[base, not]);
            assert!(!is_linear_in(&eg, addr, k));
        }
    }
}
