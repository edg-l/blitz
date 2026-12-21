//! Memory dependences between the accesses of a counted loop, measured in
//! iterations.
//!
//! A vectorized loop runs `window` consecutive iterations as one: each access,
//! in body order, does its work for all of them before the next access starts.
//! That is the scalar order exactly when no access has to see the effect of a
//! *later* access in the body from an *earlier* iteration in the same window.
//! So for every pair of accesses, at least one a store, the question is at which
//! iteration distances they touch a common byte, and a distance that
//! reordering inverts is a conflict.
//!
//! With `a` before `b` in the body, `a` at iteration `i` and `b` at iteration
//! `j`: the scalar loop runs `b` first when `j < i`, the vector loop runs `a`
//! first whenever the two iterations share a window. Every `t = i - j` in
//! `1..window` has such a pair of iterations, so an overlap at any of those
//! distances is a conflict, and one at `t <= 0` or `t >= window` is not. A
//! store paired with itself conflicts at any nonzero distance below the window:
//! one vector store writing one byte from two lanes leaves either value.
//!
//! The distance comes from the addresses' [`Linear`] forms over the counter and
//! loop-invariant leaves. Two addresses whose invariant terms agree and that
//! move the same number of bytes per iteration differ by a constant `delta`,
//! and `a` at `i` and `b` at `j` overlap when `step * (i - j) + delta` falls
//! inside `(-a.bytes, b.bytes)`. Any other pair is disjoint only if
//! [`AliasInfo`] can separate the two bases, and is otherwise unknown, which is
//! a conflict.

use std::fmt;

use crate::egraph::EGraph;
use crate::ir::op::ClassId;

use super::alias::AliasInfo;
use super::indvar::{InductionVar, Linear};

/// One load or store of the loop body.
#[derive(Clone)]
pub(super) struct Access {
    pub addr: ClassId,
    /// The address over the counter and loop-invariant leaves, or `None` when
    /// it is not linear in them.
    pub form: Option<Linear>,
    /// How many bytes it reads or writes.
    pub bytes: i64,
    pub is_store: bool,
}

impl Access {
    /// How far the address moves per iteration, in bytes.
    pub fn per_iteration(&self, iv: &InductionVar) -> Option<i64> {
        self.form
            .as_ref()?
            .coefficient(iv.class)
            .checked_mul(iv.step)
    }
}

/// Why the accesses cannot be run a window at a time: the two accesses, by
/// position in the body, and the distance in iterations at which the later one
/// touches what the earlier one does, when the addresses state it.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Conflict {
    pub first: usize,
    pub second: usize,
    pub distance: Option<i64>,
}

impl fmt::Display for Conflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pair = if self.first == self.second {
            format!("access {} overlaps itself", self.first)
        } else {
            format!("accesses {} and {} overlap", self.first, self.second)
        };
        match self.distance {
            Some(t) => write!(f, "{pair} {t} iteration(s) apart"),
            None => write!(f, "{pair} at a distance the addresses do not state"),
        }
    }
}

/// How two addresses relate across iterations.
enum Relation {
    /// No byte in common at any pair of iterations.
    Disjoint,
    /// `a` at `i` minus `b` at `j` is `per_iteration * (i - j) + delta` bytes.
    Offset {
        per_iteration: i64,
        delta: i64,
    },
    Unknown,
}

fn relation(
    a: &Access,
    b: &Access,
    iv: &InductionVar,
    alias: &AliasInfo,
    egraph: &EGraph,
) -> Relation {
    let same_base = match (&a.form, &b.form) {
        (Some(fa), Some(fb)) => {
            let invariant = |f: &Linear| {
                let mut terms = f.terms.clone();
                terms.remove(&iv.class);
                terms
            };
            invariant(fa) == invariant(fb)
        }
        _ => false,
    };
    if !same_base {
        return if alias.may_alias(a.addr, b.addr, egraph) {
            Relation::Unknown
        } else {
            Relation::Disjoint
        };
    }
    let (Some(fa), Some(fb)) = (&a.form, &b.form) else {
        unreachable!("a shared base is only stated by two forms");
    };
    match (
        a.per_iteration(iv),
        b.per_iteration(iv),
        fa.constant.checked_sub(fb.constant),
    ) {
        (Some(sa), Some(sb), Some(delta)) if sa == sb => Relation::Offset {
            per_iteration: sa,
            delta,
        },
        _ => Relation::Unknown,
    }
}

/// Whether `a` and `b` share no byte at any pair of iterations.
pub(super) fn disjoint(
    a: &Access,
    b: &Access,
    iv: &InductionVar,
    alias: &AliasInfo,
    egraph: &EGraph,
) -> bool {
    matches!(relation(a, b, iv, alias, egraph), Relation::Disjoint)
}

/// The first pair of `accesses`, given in body order, that running `window`
/// iterations at a time would reorder, or `None` when there is none.
pub(super) fn window_conflict(
    accesses: &[Access],
    iv: &InductionVar,
    window: i64,
    alias: &AliasInfo,
    egraph: &EGraph,
) -> Option<Conflict> {
    for (first, a) in accesses.iter().enumerate() {
        for (second, b) in accesses.iter().enumerate().skip(first) {
            if !a.is_store && !b.is_store {
                continue;
            }
            let conflict = |distance| Conflict {
                first,
                second,
                distance,
            };
            match relation(a, b, iv, alias, egraph) {
                Relation::Disjoint => {}
                Relation::Unknown => return Some(conflict(None)),
                Relation::Offset {
                    per_iteration,
                    delta,
                } => {
                    let overlaps = |t: i64| {
                        per_iteration
                            .checked_mul(t)
                            .and_then(|x| x.checked_add(delta))
                            .is_none_or(|x| x < b.bytes && x + a.bytes > 0)
                    };
                    if let Some(t) = (1..window).find(|&t| overlaps(t)) {
                        return Some(conflict(Some(t)));
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use smallvec::smallvec;

    use crate::egraph::ENode;
    use crate::ir::op::{Op, PureOp};
    use crate::ir::types::Type;

    /// An access at `base + per_iteration * i + constant`, with the counter
    /// `i` stepping by one.
    fn at(
        egraph: &mut EGraph,
        base: ClassId,
        per_iteration: i64,
        constant: i64,
        bytes: i64,
        is_store: bool,
    ) -> Access {
        Access {
            addr: base,
            form: Some(Linear {
                terms: BTreeMap::from([(base, 1), (counter(egraph), per_iteration)]),
                constant,
            }),
            bytes,
            is_store,
        }
    }

    fn counter(egraph: &mut EGraph) -> ClassId {
        egraph.add(ENode {
            op: Op::Pure(PureOp::BlockParam(1, 0, Type::I64)),
            children: smallvec![],
        })
    }

    fn base(egraph: &mut EGraph) -> ClassId {
        egraph.add(ENode {
            op: Op::Pure(PureOp::Param(0, Type::I64)),
            children: smallvec![],
        })
    }

    fn check(build: impl Fn(&mut EGraph, ClassId) -> Vec<Access>) -> Option<Conflict> {
        let mut egraph = EGraph::new();
        let b = base(&mut egraph);
        let iv = InductionVar {
            class: counter(&mut egraph),
            param_idx: 0,
            step: 1,
        };
        let accesses = build(&mut egraph, b);
        window_conflict(&accesses, &iv, 4, &AliasInfo::new(), &egraph)
    }

    #[test]
    fn same_element_in_its_own_iteration_is_no_conflict() {
        // a[i] = a[i] + 1
        let found = check(|g, b| vec![at(g, b, 4, 0, 4, false), at(g, b, 4, 0, 4, true)]);
        assert_eq!(found, None);
    }

    #[test]
    fn reading_what_the_previous_iteration_stored_conflicts_at_one() {
        // a[i] = a[i - 1] + 1: the load at i reads the store at i - 1.
        let found = check(|g, b| vec![at(g, b, 4, -4, 4, false), at(g, b, 4, 0, 4, true)]);
        assert_eq!(found.and_then(|c| c.distance), Some(1));
    }

    #[test]
    fn reading_ahead_of_the_store_is_no_conflict() {
        // a[i] = a[i + 1]: every load runs before the store that overwrites it.
        let found = check(|g, b| vec![at(g, b, 4, 4, 4, false), at(g, b, 4, 0, 4, true)]);
        assert_eq!(found, None);
    }

    #[test]
    fn a_store_read_back_later_in_the_body_is_no_conflict() {
        // a[i] = x; y = a[i]
        let found = check(|g, b| vec![at(g, b, 4, 0, 4, true), at(g, b, 4, 0, 4, false)]);
        assert_eq!(found, None);
    }

    #[test]
    fn a_distance_of_a_whole_window_is_no_conflict() {
        // a[i] = a[i - 4] with four iterations per window.
        let found = check(|g, b| vec![at(g, b, 4, -16, 4, false), at(g, b, 4, 0, 4, true)]);
        assert_eq!(found, None);
    }

    #[test]
    fn a_store_to_one_address_overlaps_itself() {
        let found = check(|g, b| vec![at(g, b, 0, 0, 4, true)]);
        assert_eq!(
            found.map(|c| (c.first, c.second, c.distance)),
            Some((0, 0, Some(1)))
        );
    }

    #[test]
    fn different_strides_are_unknown() {
        let found = check(|g, b| vec![at(g, b, 8, 0, 4, false), at(g, b, 4, 0, 4, true)]);
        assert_eq!(found.map(|c| c.distance), Some(None));
    }

    #[test]
    fn two_loads_never_conflict() {
        let found = check(|g, b| vec![at(g, b, 0, 0, 4, false), at(g, b, 0, 0, 4, false)]);
        assert_eq!(found, None);
    }
}
