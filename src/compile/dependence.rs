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
//!
//! # Asking when the loop runs
//!
//! Two pointers the caller passed are unknown here and known there. Where both
//! accesses move `step` bytes per iteration, their distance `d = a - b` is one
//! number for the whole loop, and the pair conflicts only for `d` inside
//! `(-a.bytes - step * t, b.bytes - step * t)` for some `t` in `1..window`.
//! The least and greatest of those bound one range a few vectors wide, however
//! many iterations run, so an [`OverlapCheck`] is a subtraction and an unsigned
//! comparison. `d = 0`, an update in place through two names, is outside it when
//! the load comes first.

use std::collections::BTreeMap;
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

/// A question only the running program can answer: whether `first - second`, both
/// evaluated on entry to the loop, lies in `low..=high`. The loop may run a window
/// at a time when it does not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct OverlapCheck {
    pub first: ClassId,
    pub second: ClassId,
    pub low: i64,
    pub high: i64,
}

/// The checks collected so far, by the difference of the two addresses' invariant
/// terms: every pair of accesses through the same two pointers is one check, its
/// range covering theirs.
#[derive(Default)]
struct Checks {
    /// Each with the constant part of its own `first - second`.
    by_bases: BTreeMap<Vec<(ClassId, i64)>, (OverlapCheck, i64)>,
}

impl Checks {
    /// Adds the pair `a` before `b`, or returns `None` where their distance changes
    /// from one iteration to the next.
    fn add(&mut self, a: &Access, b: &Access, iv: &InductionVar, window: i64) -> Option<()> {
        let step = a.per_iteration(iv)?;
        if step == 0 || b.per_iteration(iv)? != step {
            return None;
        }
        let at = |t: i64| step.checked_mul(t)?.checked_neg();
        let (one, last) = (at(1)?, at(window - 1)?);
        let low = one.min(last).checked_sub(a.bytes - 1)?;
        let high = one.max(last).checked_add(b.bytes - 1)?;

        let (fa, fb) = (a.form.as_ref()?, b.form.as_ref()?);
        let difference = fa.minus(fb)?;
        let mut bases: Vec<(ClassId, i64)> = difference.terms.into_iter().collect();
        let mut constant = difference.constant;
        let mut check = OverlapCheck {
            first: a.addr,
            second: b.addr,
            low,
            high,
        };
        // `p - q` and `q - p` are one question.
        if bases.first()?.1 < 0 {
            for (_, k) in &mut bases {
                *k = k.checked_neg()?;
            }
            constant = constant.checked_neg()?;
            check = OverlapCheck {
                first: b.addr,
                second: a.addr,
                low: high.checked_neg()?,
                high: low.checked_neg()?,
            };
        }
        match self.by_bases.get_mut(&bases) {
            None => {
                self.by_bases.insert(bases, (check, constant));
            }
            Some((merged, merged_constant)) => {
                // This pair's range in terms of the distance already asked about.
                let shift = merged_constant.checked_sub(constant)?;
                merged.low = merged.low.min(check.low.checked_add(shift)?);
                merged.high = merged.high.max(check.high.checked_add(shift)?);
            }
        }
        Some(())
    }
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
    conflict_unless(accesses, iv, window, alias, egraph, &mut |_, _| false)
}

/// What has to be asked on entry to the loop before `accesses`, given in body
/// order, may run `window` iterations at a time, or the first pair that no answer
/// would allow.
pub(super) fn overlap_checks(
    accesses: &[Access],
    iv: &InductionVar,
    window: i64,
    alias: &AliasInfo,
    egraph: &EGraph,
) -> Result<Vec<OverlapCheck>, Conflict> {
    let mut checks = Checks::default();
    let conflict = conflict_unless(accesses, iv, window, alias, egraph, &mut |a, b| {
        checks.add(a, b, iv, window).is_some()
    });
    match conflict {
        Some(conflict) => Err(conflict),
        None => Ok(checks.by_bases.into_values().map(|(c, _)| c).collect()),
    }
}

/// [`window_conflict`], with `settled` asked about each pair of unknown relation.
fn conflict_unless(
    accesses: &[Access],
    iv: &InductionVar,
    window: i64,
    alias: &AliasInfo,
    egraph: &EGraph,
    settled: &mut dyn FnMut(&Access, &Access) -> bool,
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
                Relation::Unknown if settled(a, b) => {}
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

    /// The checks for accesses `(base, bytes per iteration, constant, is_store)` of
    /// four bytes each, four iterations to a window. The ranges are of base 0 less
    /// base 1, whichever comes first in the body.
    fn checks(accesses: &[(usize, i64, i64, bool)]) -> Option<Vec<(i64, i64)>> {
        let mut egraph = EGraph::new();
        let iv = InductionVar {
            class: counter(&mut egraph),
            param_idx: 0,
            step: 1,
        };
        let bases = [0, 1].map(|param| {
            egraph.add(ENode {
                op: Op::Pure(PureOp::Param(param, Type::I64)),
                children: smallvec![],
            })
        });
        let accesses: Vec<Access> = accesses
            .iter()
            .map(|&(base, per_iteration, constant, is_store)| {
                let base = bases[base];
                at(&mut egraph, base, per_iteration, constant, 4, is_store)
            })
            .collect();
        let found = overlap_checks(&accesses, &iv, 4, &AliasInfo::new(), &egraph).ok()?;
        Some(found.iter().map(|c| (c.low, c.high)).collect())
    }

    #[test]
    fn two_pointers_are_asked_about_once() {
        // d[i] = s[i]: `s - d` may be zero, and not one to three elements below.
        assert_eq!(
            checks(&[(0, 4, 0, false), (1, 4, 0, true)]),
            Some(vec![(-15, -1)])
        );
        // d[i] = s[i] + s[i + 1]: the second load's distance is four more.
        assert_eq!(
            checks(&[(0, 4, 0, false), (0, 4, 4, false), (1, 4, 0, true)]),
            Some(vec![(-19, -1)])
        );
        // The store first and the load after it, through the same two pointers.
        assert_eq!(
            checks(&[(1, 4, 0, true), (0, 4, 0, false)]),
            Some(vec![(1, 15)])
        );
    }

    #[test]
    fn pointers_moving_at_different_speeds_are_refused() {
        assert_eq!(checks(&[(0, 8, 0, false), (1, 4, 0, true)]), None);
        assert_eq!(checks(&[(0, 0, 0, false), (1, 4, 0, true)]), None);
    }

    #[test]
    fn two_loads_never_conflict() {
        let found = check(|g, b| vec![at(g, b, 0, 0, 4, false), at(g, b, 0, 0, 4, false)]);
        assert_eq!(found, None);
    }
}
