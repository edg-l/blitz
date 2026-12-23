//! A rewrite rule as a function of one e-node.
//!
//! A rule reads one node and answers with the classes that node's value equals:
//! classes already in the graph, or ones it built for the purpose. It never
//! merges; `on_create` does, when the node has just been made and its
//! children are final.

use smallvec::SmallVec;

use crate::egraph::egraph::{EGraph, NodeSnap};
use crate::egraph::enode::ENode;
use crate::egraph::{
    addr_mode, algebraic, distributive, divide, isel, known_bits, strength, vector,
};
use crate::ir::op::ClassId;

/// The classes a node's value equals, as a rule found them.
pub type Equivalents = SmallVec<[ClassId; 2]>;

/// A rule: one node in, the classes its value equals out.
pub type NodeRule = fn(&mut EGraph, &NodeSnap) -> Equivalents;

/// Every rule family, in the order a node created under
/// [`EGraph::rewrite_on_add`] runs them.
const FAMILIES: &[&[(&str, NodeRule)]] = &[
    algebraic::RULES,
    strength::RULES,
    divide::RULES,
    distributive::RULES,
    vector::RULES,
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
    if let Some(bound) = known_bits::bound(egraph, &snap) {
        egraph.add_upper_bound(class, bound);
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
