//! A rewrite rule as a function of one e-node.
//!
//! A rule reads one node and answers with the classes that node's value equals:
//! classes already in the graph, or ones it built for the purpose. It never
//! merges. Saying what is equal and acting on it are separate, so the same rule
//! can be driven over a snapshot of the whole graph -- [`apply_rules`] -- or
//! run on a node at the moment it is created, where a merge would have nothing
//! to merge into yet.

use smallvec::SmallVec;

use crate::egraph::egraph::{EGraph, NodeSnap, snapshot_all};
use crate::egraph::enode::ENode;
use crate::egraph::{addr_mode, algebraic, distributive, isel, known_bits, strength};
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
fn apply_per_node(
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

/// Every rule family, in the order a node created under
/// [`EGraph::rewrite_on_add`] runs them.
const FAMILIES: &[&[(&str, NodeRule)]] = &[
    algebraic::RULES,
    strength::RULES,
    distributive::RULES,
    isel::RULES,
    addr_mode::RULES,
    known_bits::RULES,
];

/// How deeply a rule's result may itself be rewritten before only instruction
/// selection still runs. Every chain the rules build is short -- a
/// strength-reduced multiply is two nodes, a reassociated sum one -- so the cap
/// is a guard against a pair of rules that undo each other, not a budget.
const MAX_DEPTH: u32 = 8;

/// Rewrite a node at the moment it gets its class: compute its known bits from
/// its children's, then run every rule on it and union the class with each
/// answer.
///
/// The older class goes first in the union, so on equal ranks it stays the
/// representative and the hashcons keys naming it stay canonical. Past
/// [`MAX_DEPTH`] only instruction selection runs, since extraction has no
/// answer for a class without a machine op; it terminates by itself, because
/// no rule matches the machine ops it adds.
///
/// **A constant ends the node's rewriting.** Once the class holds a constant,
/// that is the best form any rule could find, and the remaining rules would
/// only elaborate a value already decided -- worse, a constant class collects
/// every expression that folds to it, `shl(c, k)` for each `k` among them, and
/// rules that scan a child's nodes then build one combination per pair: a
/// generated program spent minutes growing the class of `0` that way. The
/// constant needs no machine op of its own; extraction takes the `Iconst`.
pub(crate) fn on_create(egraph: &mut EGraph, class: ClassId, node: &ENode) {
    let snap = NodeSnap {
        class_id: class,
        op: node.op.clone(),
        children: node.children.clone(),
    };
    if let Some(facts) = known_bits::transfer(egraph, &snap) {
        egraph.add_known_bits(class, facts);
    }
    let families: &[&[(&str, NodeRule)]] = if egraph.rewrite_depth < MAX_DEPTH {
        FAMILIES
    } else {
        &[isel::RULES]
    };
    egraph.rewrite_depth += 1;
    'rules: for rules in families {
        for &(name, rule) in *rules {
            if egraph.get_constant(class).is_some() {
                break 'rules;
            }
            let equal = egraph.under_rule(name, |g| rule(g, &snap));
            for other in equal {
                if egraph.unionfind.find(other) != egraph.unionfind.find(class) {
                    egraph.under_rule(name, |g| g.merge(other, class));
                }
            }
        }
    }
    egraph.rewrite_depth -= 1;
}
