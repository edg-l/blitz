//! Finds the forms of a value that cannot be computed as early as the value itself.
//!
//! A class says that its forms are equal, and not where. `(a + j) - (b + j)` is `a - b` for any
//! `j`, so both are in one class, but where `j` counts a loop the first exists only inside
//! it. Extraction chooses one form for the whole function, and has to choose one whose
//! leaves are there wherever the value is used.
//!
//! The leaves that are not there from the start are block parameters and what loads, calls and
//! synchronizing operations give. Each has a point where it appears, and a form is available
//! from the latest of its leaves' points. Of two forms, the one whose point dominates the
//! other's can stand for it anywhere, and never the reverse.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::cost::CostModel;
use crate::egraph::egraph::EGraph;
use crate::egraph::enode::ENode;
use crate::egraph::extract::reachable_postorder;
use crate::ir::effectful::BlockId;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};

use super::cfg::{DomOrder, compute_idom, compute_rpo};

/// From where on a value can be computed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Available {
    /// Anywhere in the function.
    Always,
    /// After so many operations of the block with this index.
    From(usize, usize),
    /// Two of its leaves appear in blocks of which neither dominates the other.
    Nowhere,
}

struct Points {
    dom: DomOrder,
    block_index: BTreeMap<BlockId, usize>,
    /// Where the results of effectful operations appear, by class.
    results: BTreeMap<ClassId, Available>,
}

impl Points {
    fn new(func: &Function, egraph: &EGraph) -> Self {
        let rpo = compute_rpo(func);
        let mut points = Self {
            dom: DomOrder::new(&compute_idom(func, &rpo)),
            block_index: BTreeMap::new(),
            results: BTreeMap::new(),
        };
        for (index, block) in func.blocks.iter().enumerate() {
            points.block_index.insert(block.id, index);
            for (at, op) in block.ops.iter().enumerate() {
                for result in op.results() {
                    let class = egraph.find_immutable(result.class());
                    let from = Available::From(index, at + 1);
                    let known = points.results.get(&class);
                    // Loads of one value share a class, and the first of them has it.
                    if known.is_none_or(|&known| points.is_earlier(from, known)) {
                        points.results.insert(class, from);
                    }
                }
            }
        }
        points
    }

    /// Whether `a` comes before `b` on every way to `b`.
    fn is_earlier(&self, a: Available, b: Available) -> bool {
        use Available::{Always, From, Nowhere};
        match (a, b) {
            (Nowhere, _) | (Always, Always) | (From(..), Always) => false,
            (Always, _) | (From(..), Nowhere) => true,
            (From(a_block, a_at), From(b_block, b_at)) if a_block == b_block => a_at < b_at,
            (From(a, _), From(b, _)) => self.dom.dominates(a, b),
        }
    }

    /// From where on there is both `a` and `b`.
    fn both(&self, a: Available, b: Available) -> Available {
        if a == b || self.is_earlier(a, b) {
            b
        } else if self.is_earlier(b, a) {
            a
        } else {
            Available::Nowhere
        }
    }

    /// From where on `node` of `class` can be computed, or `None` where that is not known of
    /// one of its operands yet.
    fn of_node(
        &self,
        egraph: &EGraph,
        class: ClassId,
        node: &ENode,
        known: &[Option<Available>],
    ) -> Option<Available> {
        if let Op::Pure(PureOp::BlockParam(block, ..)) = node.op {
            // A block that was removed leaves the nodes of its parameters behind.
            let index = self.block_index.get(&block);
            return Some(index.map_or(Available::Nowhere, |&index| Available::From(index, 0)));
        }
        let is_result = matches!(
            node.op,
            Op::Pseudo(
                PseudoOp::LoadResult(..)
                    | PseudoOp::CallResult(..)
                    | PseudoOp::SecondResult(..)
                    | PseudoOp::SyncResult(..)
            )
        );
        if is_result {
            let from = self.results.get(&class).copied();
            return Some(from.unwrap_or(Available::Nowhere));
        }
        let operands = node
            .children
            .iter()
            .filter(|&&child| child != ClassId::NONE);
        operands
            .map(|&child| known[egraph.find_immutable(child).0 as usize])
            .try_fold(Available::Always, |all, one| Some(self.both(all, one?)))
    }
}

/// The nodes extraction may not choose, as the class and the node's position in it: those of
/// which the class has another that is available earlier.
pub(super) fn too_late(
    func: &Function,
    egraph: &EGraph,
    roots: &[ClassId],
    cost_model: &CostModel,
) -> BTreeSet<(ClassId, usize)> {
    let points = Points::new(func, egraph);
    let order = reachable_postorder(egraph, roots);
    // Only forms the processor has, since extraction chooses among those.
    let nodes = |class: ClassId| {
        let nodes = egraph.class(class).nodes.iter().enumerate();
        nodes.filter(|(_, node)| cost_model.cost(&node.op) < f64::INFINITY)
    };
    // Operands come first in the order, so one round does, except for classes that contain
    // themselves. Every change makes a class known or its point earlier, so this ends.
    let last = order.iter().map(|class| class.0 as usize).max();
    let mut known: Vec<Option<Available>> = vec![None; last.map_or(0, |last| last + 1)];
    let mut changed = true;
    while changed {
        let (mut any_unknown, mut any_changed) = (false, false);
        for &class in &order {
            let before = known[class.0 as usize];
            let mut best = before;
            for (_, node) in nodes(class) {
                let from = points.of_node(egraph, class, node, &known);
                any_unknown |= from.is_none();
                let is_better = |from| best.is_none_or(|best| points.is_earlier(from, best));
                if from.is_some_and(is_better) {
                    best = from;
                }
                if best == Some(Available::Always) {
                    break;
                }
            }
            known[class.0 as usize] = best;
            any_changed |= best != before;
        }
        changed = any_unknown && any_changed;
    }
    let mut late = BTreeSet::new();
    for &class in &order {
        let Some(best) = known[class.0 as usize] else {
            continue;
        };
        if nodes(class).nth(1).is_none() {
            continue;
        }
        for (i, node) in nodes(class) {
            let from = points.of_node(egraph, class, node, &known);
            if from.is_some_and(|from| points.is_earlier(best, from)) {
                late.insert((class, i));
            }
        }
    }
    late
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::op::MachOp;
    use crate::ir::types::Type;

    /// The distance between two pointers is also the distance between them both moved by a
    /// loop's counter, which is not there before the loop.
    #[test]
    fn a_form_with_a_loop_counter_is_too_late_for_what_is_known_before() {
        let mut b = FunctionBuilder::new("f", &[Type::I64, Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let (header, state) = b.create_block_with_params(&[Type::I64]);
        b.jump(header, &[p[0]]);
        b.set_block(header);
        b.ret(Some(state[0]));
        let mut func = b.finalize().expect("valid IR");
        let mut egraph = func.egraph.take().expect("the builder's graph");

        let (x, y) = (func.param_class_ids[0], func.param_class_ids[1]);
        let counter = egraph.block_param_class(header, 0).expect("a parameter");
        let mut both = |op: MachOp, a, b| egraph.add_op(op, &[a, b]);
        let before = both(MachOp::X86Sub, x, y);
        let moved_x = both(MachOp::X86Lea2, x, counter);
        let moved_y = both(MachOp::X86Lea2, y, counter);
        let inside = both(MachOp::X86Sub, moved_x, moved_y);
        egraph.merge(before, inside);
        egraph.rebuild();

        let class = egraph.find_immutable(before);
        let late = too_late(&func, &egraph, &[class], &CostModel::new());
        let nodes = &egraph.class(class).nodes;
        let refused: Vec<_> = late.iter().map(|&(_, i)| nodes[i].children[0]).collect();
        assert_eq!(refused, [egraph.find_immutable(moved_x)]);
    }
}
