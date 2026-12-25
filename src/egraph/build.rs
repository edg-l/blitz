//! Rewriting by rebuilding: the pre-rule graph copied into a fresh one with
//! every rule running as each node is created.
//!
//! The copy goes children first, so when a node is created every class it
//! names is already final -- rewritten, unioned with what its rules found, its
//! known bits computed. That is the property equality saturation iterates to a
//! fixpoint to approximate, and here it holds by construction: a rule sees each
//! node once, and nothing it could have seen arrives later. Instruction
//! selection is one of those rules, so every class leaves with a machine op.
//!
//! Only classes the roots reach are copied, so whatever the passes before the
//! build left unreachable is gone from the result.

use smallvec::SmallVec;

use crate::egraph::egraph::EGraph;
use crate::egraph::enode::ENode;
use crate::ir::function::Function;
use crate::ir::op::ClassId;
use crate::ir::source::Line;

/// The rewritten graph, and where each old class went.
pub struct Rebuilt {
    pub egraph: EGraph,
    /// Indexed by old class id; `None` for a class the roots do not reach.
    map: Vec<Option<ClassId>>,
}

impl Rebuilt {
    /// Points everything in `func` that names a class of `old` at what it became.
    pub(crate) fn rename_in(&self, func: &mut Function, old: &EGraph) {
        let ops = func.blocks.iter_mut().flat_map(|block| &mut block.ops);
        ops.for_each(|op| op.for_each_class_id_mut(|class| self.rename(class, old)));
        func.param_class_ids
            .iter_mut()
            .for_each(|class| self.rename(class, old));
    }

    /// Makes `class`, one of `old` that the roots reach, what it became.
    pub(crate) fn rename(&self, class: &mut ClassId, old: &EGraph) {
        if *class == ClassId::NONE {
            return;
        }
        let canon = old.find_immutable(*class);
        *class = self
            .class(canon)
            .unwrap_or_else(|| panic!("root {canon:?} was not rebuilt"));
    }

    /// The new class `old` became, or `None` if the roots do not reach it.
    pub fn class(&self, old_canon: ClassId) -> Option<ClassId> {
        self.map.get(old_canon.0 as usize).copied().flatten()
    }
}

/// Copy every class reachable from `roots` into a fresh graph, rewriting each
/// node as it is created.
///
/// Classes are visited in post-order, children before parents, which builds an
/// acyclic graph completely in one sweep. A graph the rules have already run
/// over is not acyclic -- `Add(a, 0)` sits in `a`'s own class -- so a node one of
/// whose children is not built yet waits, and the sweep repeats until no node
/// is added. A cycle then resolves through whichever of its classes has
/// another way in, and a node reachable only around the cycle is dropped:
/// it says nothing the class's other nodes do not. A reachable class that ends
/// with no node built would be a graph no pass produces, and is a panic naming
/// it.
pub fn rebuild_with_rules(old: &EGraph, roots: &[ClassId]) -> Rebuilt {
    rebuild(old, roots, true)
}

/// Copies every class reachable from `roots` into a fresh graph, as it is.
pub fn copy_reachable(old: &EGraph, roots: &[ClassId]) -> Rebuilt {
    rebuild(old, roots, false)
}

fn rebuild(old: &EGraph, roots: &[ClassId], with_rules: bool) -> Rebuilt {
    let mut new = EGraph::new();
    new.rewrite_on_add = with_rules;
    new.features = old.features;
    let mut map: Vec<Option<ClassId>> = vec![None; old.classes.len()];

    let order = postorder(old, roots);
    let mut added: Vec<Vec<bool>> = order
        .iter()
        .map(|&c| vec![false; old.class(c).nodes.len()])
        .collect();
    loop {
        let mut progress = false;
        for (pos, &class) in order.iter().enumerate() {
            for (n, node) in old.class(class).nodes.iter().enumerate() {
                if added[pos][n] {
                    continue;
                }
                let children: Option<SmallVec<[ClassId; 2]>> = node
                    .children
                    .iter()
                    .map(|&child| {
                        if child == ClassId::NONE {
                            Some(ClassId::NONE)
                        } else {
                            map[old.find_immutable(child).0 as usize].map(|c| new.find(c))
                        }
                    })
                    .collect();
                let Some(children) = children else {
                    continue;
                };
                added[pos][n] = true;
                progress = true;
                // What the rules make of a node belongs to its line too.
                new.line = old.class(class).line;
                let id = new.add(ENode {
                    op: node.op.clone(),
                    children,
                });
                let slot = &mut map[class.0 as usize];
                match *slot {
                    Some(first) => {
                        let first = new.find(first);
                        *slot = Some(new.merge(first, id));
                    }
                    None => {
                        // Facts a pass recorded on the old class, which no
                        // node's own rules can rederive -- a loop index proved
                        // non-negative from its exit test. Here, before any
                        // parent exists to read them.
                        new.add_known_bits(id, old.get_known_bits(class));
                        new.add_upper_bound(id, old.class(class).upper_bound);
                        *slot = Some(new.find(id));
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    if let Some(&class) = order.iter().find(|c| map[c.0 as usize].is_none()) {
        panic!(
            "rebuild: class {class:?} has no node whose children could be built: {:?}",
            old.class(class).nodes
        );
    }

    new.rewrite_on_add = false;
    new.line = Line::NONE;
    new.rebuild();
    for entry in map.iter_mut().flatten() {
        *entry = new.find(*entry);
    }
    Rebuilt { egraph: new, map }
}

/// The canonical classes reachable from `roots`, each after every child that
/// does not lead back to it.
///
/// Iterative, because a chain of arithmetic can be thousands of classes deep
/// and the recursion would be the stack's. Deterministic: roots in id order,
/// children in node order.
fn postorder(old: &EGraph, roots: &[ClassId]) -> Vec<ClassId> {
    let mut roots: Vec<ClassId> = roots
        .iter()
        .filter(|&&r| r != ClassId::NONE)
        .map(|&r| old.find_immutable(r))
        .collect();
    roots.sort_by_key(|c| c.0);
    roots.dedup();

    let mut seen = vec![false; old.classes.len()];
    let mut order = Vec::new();
    // (class, children already pushed)
    let mut stack: Vec<(ClassId, bool)> = roots.iter().rev().map(|&r| (r, false)).collect();
    while let Some((class, expanded)) = stack.pop() {
        if expanded {
            order.push(class);
            continue;
        }
        if seen[class.0 as usize] {
            continue;
        }
        seen[class.0 as usize] = true;
        stack.push((class, true));
        for node in old.class(class).nodes.iter().rev() {
            for &child in node.children.iter().rev() {
                if child == ClassId::NONE {
                    continue;
                }
                let child = old.find_immutable(child);
                if !seen[child.0 as usize] {
                    stack.push((child, false));
                }
            }
        }
    }
    order
}
