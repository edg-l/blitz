//! A rewrite rule as a function of one e-node.
//!
//! A rule reads one node and answers with the classes that node's value equals:
//! classes already in the graph, or ones it built for the purpose. It never
//! merges. Saying what is equal and acting on it are separate, so the same rule
//! can be driven over a snapshot of the whole graph -- [`apply_per_node`] -- or
//! run on a node at the moment it is created, where a merge would have nothing
//! to merge into yet.

use smallvec::SmallVec;

use crate::egraph::egraph::{EGraph, NodeSnap, snapshot_all};
use crate::ir::op::ClassId;

/// The classes a node's value equals, as a rule found them.
pub type Equivalents = SmallVec<[ClassId; 2]>;

/// A rule: one node in, the classes its value equals out.
pub type NodeRule = fn(&mut EGraph, &NodeSnap) -> Equivalents;

/// Run each of `rules` in order over one snapshot of the graph, each under its
/// name for `BLITZ_DEBUG=merges`. A node a rule adds is first read by the next
/// call. Returns whether any union joined two classes.
pub fn apply_rules(egraph: &mut EGraph, rules: &[(&'static str, NodeRule)]) -> bool {
    let snaps = snapshot_all(egraph);
    let mut changed = false;
    for &(name, rule) in rules {
        changed |= egraph.under_rule(name, |g| apply_per_node(g, &snaps, rule));
    }
    changed
}

/// Run `rule` over every node in `snaps`, unioning each node's class with what
/// it answers. Returns whether any union joined two classes.
///
/// Unions are applied after each node's rule returns and before the next node
/// is read, so a later node sees an earlier node's merges, as it would if the
/// rule had merged them itself.
pub fn apply_per_node(
    egraph: &mut EGraph,
    snaps: &[NodeSnap],
    mut rule: impl FnMut(&mut EGraph, &NodeSnap) -> Equivalents,
) -> bool {
    let mut changed = false;
    for snap in snaps {
        for equal in rule(egraph, snap) {
            if egraph.unionfind.find_immutable(equal)
                != egraph.unionfind.find_immutable(snap.class_id)
            {
                egraph.merge(snap.class_id, equal);
                changed = true;
            }
        }
    }
    changed
}
