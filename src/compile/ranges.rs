//! What a value can be in one block: its arithmetic, the branches above it, and the ways into a
//! join.
//!
//! ```text
//! B: branch b > 40 -> A, J(b)      b = x & 63 is in 0..=63, and in 41..=63 in A
//! A: jump J(b - 40)                b - 40 is in 1..=23 there
//! J(p):                            p is in 0..=63
//! ```
//!
//! The answers hold where they are asked for and are not facts about a class: a class is one
//! value wherever it is computed, and `b - 40` is negative above the branch. A reader changes
//! what the blocks below compute, and records nothing in the e-graph.

use std::collections::{BTreeMap, HashMap};

use crate::egraph::EGraph;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use super::cfg::{
    BlockList, DomOrder, block_id_to_idx, compute_idom, compute_rpo, predecessor_indices,
};
use super::indvar::{header_arg, largest_value, single_node};
use super::range_check::bound;

/// The values from `low` to `high`, both included, read as signed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Range {
    pub(super) low: i128,
    pub(super) high: i128,
}

impl Range {
    /// Every value of `ty`.
    pub(super) fn whole(ty: &Type) -> Self {
        let half = 1i128 << (ty.bit_width() - 1);
        Range {
            low: -half,
            high: half - 1,
        }
    }

    fn and(self, other: Self) -> Self {
        Range {
            low: self.low.max(other.low),
            high: self.high.min(other.high),
        }
    }

    fn or(self, other: Self) -> Self {
        Range {
            low: self.low.min(other.low),
            high: self.high.max(other.high),
        }
    }

    /// The range of each value plus `k`, or `None` where one of them wraps.
    fn plus(self, k: i128, whole: Self) -> Option<Self> {
        let moved = Range {
            low: self.low + k,
            high: self.high + k,
        };
        (moved.low >= whole.low && moved.high <= whole.high).then_some(moved)
    }
}

/// Answers for one function as it stands. A pass that changes it asks first.
pub(super) struct Ranges<'a> {
    func: &'a Function,
    preds: Vec<BlockList>,
    index: BTreeMap<BlockId, usize>,
    below: DomOrder,
    /// Each block's place in reverse postorder. A way into a block from one no earlier closes
    /// a loop.
    place: Vec<usize>,
    /// What the one way into a block proves about a value, by the value.
    proved: BTreeMap<ClassId, Vec<(usize, Range)>>,
    largest: BTreeMap<ClassId, Option<u64>>,
    known: HashMap<(ClassId, usize), Range>,
}

impl<'a> Ranges<'a> {
    pub(super) fn new(func: &'a Function, egraph: &EGraph) -> Self {
        let rpo = compute_rpo(func);
        let mut place = vec![usize::MAX; func.blocks.len()];
        for (at, &b) in rpo.iter().enumerate() {
            place[b] = at;
        }
        let preds = predecessor_indices(func);
        let mut proved: BTreeMap<ClassId, Vec<(usize, Range)>> = BTreeMap::new();
        for (b, preds) in preds.iter().enumerate() {
            if let &[from] = preds.as_slice()
                && let Some((x, range)) = proved_by_edge(func, egraph, from, b)
            {
                proved.entry(x).or_default().push((b, range));
            }
        }
        Ranges {
            func,
            preds,
            index: block_id_to_idx(func),
            below: DomOrder::new(&compute_idom(func, &rpo)),
            place,
            proved,
            largest: BTreeMap::new(),
            known: HashMap::new(),
        }
    }

    /// What integer `c` can be in `block`, which computes it or reads it.
    pub(super) fn at(&mut self, egraph: &EGraph, c: ClassId, block: usize) -> Range {
        let c = egraph.unionfind.find_immutable(c);
        if let Some(&range) = self.known.get(&(c, block)) {
            return range;
        }
        let whole = Range::whole(&egraph.class(c).ty);
        let preds = &self.preds;
        let most = largest_value(self.func, egraph, &|| &preds[..], c, &mut self.largest);
        let mut range = match most.map(i128::from) {
            Some(high) if high <= whole.high => Range { low: 0, high },
            _ => whole,
        };
        for &(from, proved) in self.proved.get(&c).into_iter().flatten() {
            if self.below.dominates(from, block) {
                range = range.and(proved);
            }
        }
        if let Some(made) = self.made_from_operands(egraph, c, block, whole) {
            range = range.and(made);
        }
        self.known.insert((c, block), range);
        range
    }

    /// What the operation that makes `c` says, given its operands in `block`.
    fn made_from_operands(
        &mut self,
        egraph: &EGraph,
        c: ClassId,
        block: usize,
        whole: Range,
    ) -> Option<Range> {
        let node = single_node(egraph, c)?;
        let constant = |i: usize| egraph.get_constant(node.children[i]);
        match &node.op {
            Op::Pure(PureOp::Add) => {
                let (x, (k, _)) = match (constant(0), constant(1)) {
                    (None, Some(k)) => (node.children[0], k),
                    (Some(k), None) => (node.children[1], k),
                    _ => return None,
                };
                self.at(egraph, x, block).plus(k.into(), whole)
            }
            Op::Pure(PureOp::Sub) => {
                let (k, _) = constant(1)?;
                let x = self.at(egraph, node.children[0], block);
                x.plus(-i128::from(k), whole)
            }
            Op::Pure(PureOp::BlockParam(join, param, _)) => {
                self.of_param(egraph, *self.index.get(join)?, *param as usize, block)
            }
            _ => None,
        }
    }

    /// What the ways into `join` pass for its parameter, unless one of them closes a loop.
    fn of_param(
        &mut self,
        egraph: &EGraph,
        join: usize,
        param: usize,
        block: usize,
    ) -> Option<Range> {
        let preds = self.preds[join].clone();
        let is_join = preds.iter().all(|&p| self.place[p] < self.place[join]);
        if !is_join || !self.below.dominates(join, block) {
            return None;
        }
        let mut all: Option<Range> = None;
        for &from in &preds {
            let arg = header_arg(self.func, from, self.func.blocks[join].id, param)?;
            let arg = egraph.unionfind.find_immutable(arg);
            let mut passed = self.at(egraph, arg, from);
            if let Some((x, range)) = proved_by_edge(self.func, egraph, from, join)
                && x == arg
            {
                passed = passed.and(range);
            }
            all = Some(all.map_or(passed, |all| all.or(passed)));
        }
        all
    }
}

/// The value `from` branches on and what it can be on the way to `to`, where only one side of
/// the branch goes there.
fn proved_by_edge(
    func: &Function,
    egraph: &EGraph,
    from: usize,
    to: usize,
) -> Option<(ClassId, Range)> {
    let Some(EffectfulOp::Branch {
        bb_true, bb_false, ..
    }) = func.blocks[from].ops.last()
    else {
        return None;
    };
    if bb_true == bb_false {
        return None;
    }
    let (x, bound) = bound(func, egraph, from, *bb_true == func.blocks[to].id)?;
    let range = bound.range(&egraph.class(x).ty)?;
    Some((x, range))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::{FunctionBuilder, Value};
    use crate::ir::condcode::CondCode;

    /// `b = p0 & 63; if (b > end) b = b - 40;`, and what the join's `b` can be.
    fn after_wrapping(end: i64) -> Range {
        let one = [Type::I32];
        let mut b = FunctionBuilder::new("f", &one, &one);
        let x = b.params()[0];
        let arm = b.create_block();
        let (join, merged) = b.create_block_with_params(&one);
        let constant = |b: &mut FunctionBuilder, k| b.iconst(k, Type::I32);
        let mask = constant(&mut b, 63);
        let low = b.and(x, mask);
        let end = constant(&mut b, end);
        let past = b.icmp(CondCode::Sgt, low, end);
        b.branch(past, arm, join, &[], &[low]);
        b.set_block(arm);
        let size = constant(&mut b, 40);
        let wrapped: Value = b.sub(low, size);
        b.jump(join, &[wrapped]);
        b.set_block(join);
        b.ret(Some(merged[0]));
        let func = &mut b.finalize().expect("a diamond with one arm");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        let merged = egraph.block_param_class(join, 0).expect("the join's value");
        let at = func.blocks.iter().position(|b| b.id == join);
        Ranges::new(func, &egraph).at(&egraph, merged, at.expect("the join"))
    }

    #[test]
    fn a_join_holds_what_each_way_in_proves() {
        assert_eq!(after_wrapping(40), Range { low: 0, high: 40 });
        assert_eq!(after_wrapping(38), Range { low: -1, high: 38 });
    }
}
