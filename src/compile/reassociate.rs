//! Reassociation: a loop's sum takes the operand that is ready last, last.
//!
//! ```text
//! p' = (p + a) + b      two steps between one round's p and the next's
//! p' = (a + b) + p      one
//! ```
//!
//! # Why
//!
//! `p` is the previous round's result. Whatever is added after it, the next round
//! waits for, while `a + b` is computed as far ahead as the processor looks. Both
//! forms hold the same operations, so only a loop that waits on its chain gains.
//!
//! # How
//!
//! [`Timing`] runs the loop for a few rounds with every operation starting as soon as
//! its operands are ready. A value on the slowest chain is ready later each round by
//! the chain's whole length. A sum on that chain is taken apart into its terms, and put
//! together with the chained ones at the end.
//!
//! The new order may need a register and a copy more, so it is kept only where the
//! rounds get shorter once the units the operations need are counted too.
//!
//! # What it leaves alone
//!
//! Floats, whose sums round differently in another order, and a partial sum that
//! something else reads, which would be computed twice.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::vector::VecOp;

use super::barrier::terminator_edges;
use super::cfg::{collect_roots, compute_rpo, natural_loops};
use super::indvar::single_node;
use super::licm::ExtraRoots;

/// Integer operations started each cycle, and memory accesses.
const ALUS: u32 = 4;
const PORTS: u32 = 2;

/// Rounds run before the time per round is read off, and the rounds it is read over.
const SETTLE: u32 = 8;
const MEASURE: u32 = 8;

/// A sum in the order its operands are taken.
struct Order {
    /// Each operand, with whether it is subtracted.
    terms: Vec<(ClassId, bool)>,
    /// How many of them come before those on the chain.
    early: usize,
}

/// Reorders the sums of every innermost loop that gains. Returns whether any did.
pub(super) fn run_reassociate(
    func: &mut Function,
    egraph: &mut EGraph,
    extra_roots: &mut ExtraRoots,
) -> bool {
    let loops = natural_loops(func);
    if loops.is_empty() {
        return false;
    }
    let order = compute_rpo(func);
    let readers = Readers::new(func, egraph);
    let mut sums = BTreeMap::new();
    for (&header, body) in &loops {
        if body.iter().any(|b| *b != header && loops.contains_key(b)) {
            continue;
        }
        let blocks: Vec<usize> = order.iter().copied().filter(|b| body.contains(b)).collect();
        let found = reorder(func, egraph, &blocks, &readers);
        if crate::trace::enabled_for("reassociate", &func.name)
            && let Some((before, after, found)) = &found
        {
            eprintln!(
                "[reassociate] {}: loop at b{header}: {} sum(s), {before} to {after} cycles over \
                 {MEASURE} rounds",
                func.name,
                found.len()
            );
        }
        sums.extend(found.into_iter().flat_map(|(_, _, found)| found));
    }
    if sums.is_empty() {
        return false;
    }

    let mut rebuild = Rebuild {
        sums,
        done: HashMap::new(),
    };
    for block in &mut func.blocks {
        for op in &mut block.ops {
            op.for_each_class_id_mut(|c| *c = rebuild.value(egraph, *c));
        }
    }
    for class in extra_roots.values_mut().flatten() {
        *class = rebuild.value(egraph, *class);
    }
    true
}

/// The sums of one loop that are worth taking in another order, with the cycles
/// [`MEASURE`] rounds take before and after.
fn reorder(
    func: &Function,
    egraph: &EGraph,
    blocks: &[usize],
    readers: &Readers,
) -> Option<(u32, u32, BTreeMap<ClassId, Order>)> {
    let none = BTreeMap::new();
    let before = Timing::new(func, egraph, blocks, &none)?;
    if before.chain <= before.units(0) {
        return None;
    }
    let chained: Vec<ClassId> = before
        .grows
        .iter()
        .filter(|&(_, &by)| by == before.chain)
        .map(|(&c, _)| c)
        .collect();
    let mut inner = BTreeSet::new();
    for &c in &chained {
        if let Some((sum, node)) = sum_of(egraph, c) {
            let parts = node.children.iter().map(|&k| egraph.find_immutable(k));
            inner.extend(parts.filter(|&k| readers.is_part(egraph, k, &sum)));
        }
    }
    let mut found = BTreeMap::new();
    for &c in chained.iter().filter(|c| !inner.contains(c)) {
        if readers.under_several_forms.contains(&c) {
            continue;
        }
        let Some((sum, _)) = sum_of(egraph, c) else {
            continue;
        };
        let mut terms = Vec::new();
        readers.terms(egraph, c, &sum, (0, false), &mut terms);
        let is_late = |c: ClassId| before.grows.get(&c) == Some(&before.chain);
        // Stable, so neither group changes its own order.
        terms.sort_by_key(|t| is_late(t.class));
        let (late, early): (Vec<&Term>, Vec<&Term>) = terms.iter().partition(|t| is_late(t.class));
        // The additions the first late term goes through when every early one is
        // already in the value it is added to.
        let least = late.len() - usize::from(early.is_empty() && !late.is_empty());
        if late.iter().any(|t| t.depth > least) {
            let order = Order {
                early: early.len(),
                terms: terms.iter().map(|t| (t.class, t.minus)).collect(),
            };
            found.insert(c, order);
        }
    }
    if found.is_empty() {
        return None;
    }
    let after = Timing::new(func, egraph, blocks, &found)?;
    let was = before.chain.max(before.units(0));
    let is = after.chain.max(after.units(found.len() as u32));
    (is < was).then_some((was, is, found))
}

/// An operation whose operands can be taken in any order, and the one that undoes it.
#[derive(Clone, PartialEq)]
struct Sum {
    add: PureOp,
    sub: Option<PureOp>,
}

/// The sum `c` is, with the node that says so.
fn sum_of(egraph: &EGraph, c: ClassId) -> Option<(Sum, &ENode)> {
    let node = single_node(egraph, c)?;
    let Op::Pure(op) = &node.op else {
        return None;
    };
    let lanes = |op| PureOp::Vec(op);
    let (add, sub) = match op {
        PureOp::Add | PureOp::Sub => (PureOp::Add, Some(PureOp::Sub)),
        PureOp::Vec(VecOp::Add(l) | VecOp::Sub(l)) => {
            (lanes(VecOp::Add(*l)), Some(lanes(VecOp::Sub(*l))))
        }
        PureOp::Mul
        | PureOp::And
        | PureOp::Or
        | PureOp::Xor
        | PureOp::Vec(VecOp::Mul(_) | VecOp::And | VecOp::Or | VecOp::Xor) => (op.clone(), None),
        _ => return None,
    };
    Some((Sum { add, sub }, node))
}

/// One operand of a whole sum.
struct Term {
    class: ClassId,
    minus: bool,
    /// The additions between it and the sum.
    depth: usize,
}

/// Who reads each value of the function.
struct Readers {
    count: HashMap<ClassId, u32>,
    /// Everything a value with several forms is computed from. Such a value is not this
    /// pass's to rebuild.
    under_several_forms: BTreeSet<ClassId>,
}

impl Readers {
    fn new(func: &Function, egraph: &EGraph) -> Self {
        let mut count: HashMap<ClassId, u32> = HashMap::new();
        for block in &func.blocks {
            for op in &block.ops {
                op.for_each_class_id(|c| {
                    if c != ClassId::NONE {
                        *count.entry(egraph.find_immutable(c)).or_insert(0) += 1;
                    }
                });
            }
        }
        let children = |c: ClassId| {
            let nodes = egraph.class(c).nodes.iter();
            nodes
                .flat_map(|n| &n.children)
                .filter(|k| **k != ClassId::NONE)
                .map(|&k| egraph.find_immutable(k))
        };
        let mut live = BTreeSet::new();
        let mut work = collect_roots(func, egraph);
        while let Some(c) = work.pop() {
            if c != ClassId::NONE && live.insert(c) {
                for child in children(c) {
                    *count.entry(child).or_insert(0) += 1;
                    work.push(child);
                }
            }
        }
        let mut under_several_forms = BTreeSet::new();
        work.extend(live.iter().filter(|&&c| egraph.class(c).nodes.len() > 1));
        while let Some(c) = work.pop() {
            if under_several_forms.insert(c) {
                work.extend(children(c));
            }
        }
        Readers {
            count,
            under_several_forms,
        }
    }

    /// Whether `c` is a partial `sum` that only the rest of the sum reads.
    fn is_part(&self, egraph: &EGraph, c: ClassId, sum: &Sum) -> bool {
        self.count.get(&c) == Some(&1) && sum_of(egraph, c).is_some_and(|(s, _)| s == *sum)
    }

    /// Adds what `c`, a `sum` found at `(depth, minus)` in a larger one, is the sum of
    /// to `terms`.
    fn terms(
        &self,
        egraph: &EGraph,
        c: ClassId,
        sum: &Sum,
        (depth, minus): (usize, bool),
        terms: &mut Vec<Term>,
    ) {
        let node = single_node(egraph, c).expect("a sum has one form");
        let subtracts = matches!(&node.op, Op::Pure(op) if Some(op) == sum.sub.as_ref());
        for (i, &child) in node.children.iter().enumerate() {
            let class = egraph.find_immutable(child);
            let (depth, minus) = (depth + 1, minus ^ (i == 1 && subtracts));
            if self.is_part(egraph, class, sum) {
                self.terms(egraph, class, sum, (depth, minus), terms);
            } else {
                terms.push(Term {
                    class,
                    minus,
                    depth,
                });
            }
        }
    }
}

/// When the values of a loop are ready, with nothing but operands to wait for.
struct Timing {
    /// How much later the slowest value a back edge passes is ready after [`MEASURE`]
    /// more rounds.
    chain: u32,
    /// The same for every value the loop computes.
    grows: BTreeMap<ClassId, u32>,
    /// The arithmetic and the memory accesses of one round.
    work: u32,
    accesses: u32,
}

impl Timing {
    /// Times the loop of `blocks`, the header first and in reverse postorder, with
    /// `sums` taken in the order given. `None` where it holds something that takes a time
    /// of its own, such as a call.
    fn new(
        func: &Function,
        egraph: &EGraph,
        blocks: &[usize],
        sums: &BTreeMap<ClassId, Order>,
    ) -> Option<Self> {
        let ids: BTreeSet<BlockId> = blocks.iter().map(|&b| func.blocks[b].id).collect();
        let header = func.blocks[blocks[0]].id;
        let mut round = Round {
            egraph,
            sums,
            given: HashMap::new(),
            ready: HashMap::new(),
        };
        for &id in &ids {
            let params = egraph.block_params_of(id);
            round.given.extend(params.map(|(_, c)| (c, 0)));
        }
        let mut settled = HashMap::new();
        let mut settled_chain = 0;
        let mut chain = 0;
        let mut accesses = 0;
        for i in 0..SETTLE + MEASURE {
            round.ready.clear();
            accesses = 0;
            let mut passed: HashMap<ClassId, u32> = HashMap::new();
            for &b in blocks {
                let (term, effects) = func.blocks[b].ops.split_last()?;
                for op in effects {
                    match op {
                        EffectfulOp::Load { addr, result, .. } => {
                            let at = round.at(addr.class()).unwrap_or(0) + LOAD;
                            round
                                .given
                                .insert(egraph.find_immutable(result.class()), at);
                        }
                        EffectfulOp::Store { addr, val, .. } => {
                            round.at(addr.class());
                            round.at(val.class());
                        }
                        _ => return None,
                    }
                    accesses += 1;
                }
                if let EffectfulOp::Branch { cond, .. } = term {
                    round.at(cond.class());
                }
                for (target, args) in terminator_edges(term) {
                    if !ids.contains(&target) {
                        continue;
                    }
                    for (j, arg) in args.class_ids().enumerate() {
                        let Some(param) = egraph.block_param_class(target, j as u32) else {
                            continue;
                        };
                        let at = round.at(arg).unwrap_or(0);
                        let latest = passed.entry(param).or_insert(0);
                        *latest = at.max(*latest);
                        if target != header {
                            round.given.insert(param, *latest);
                        }
                    }
                }
            }
            let to_header = egraph.block_params_of(header);
            let latest = to_header.filter_map(|(_, c)| passed.get(&c).copied()).max();
            chain = latest.unwrap_or(0) - settled_chain;
            if i + 1 == SETTLE {
                settled = round.all();
                settled_chain = chain;
            }
            if i + 1 < SETTLE + MEASURE {
                round.given.extend(passed);
            }
        }
        let mut work = Work {
            round: &round,
            seen: BTreeSet::new(),
            count: 0,
        };
        for &b in blocks {
            for op in &func.blocks[b].ops {
                match op {
                    EffectfulOp::Load { addr, .. } => work.address(addr.class()),
                    EffectfulOp::Store { addr, val, .. } => {
                        work.address(addr.class());
                        work.value(val.class());
                    }
                    _ => op.for_each_class_id(|c| work.value(c)),
                }
            }
        }
        let work = work.count;
        Some(Timing {
            chain,
            work,
            accesses,
            grows: round
                .all()
                .into_iter()
                .filter_map(|(c, at)| Some((c, at.checked_sub(*settled.get(&c)?)?)))
                .collect(),
        })
    }

    /// The cycles [`MEASURE`] rounds keep the units busy for, with `more` operations each.
    fn units(&self, more: u32) -> u32 {
        let arithmetic = (self.work + more) * MEASURE / ALUS;
        arithmetic.max(self.accesses * MEASURE / PORTS)
    }
}

const LOAD: u32 = 4;

/// One round of a loop.
struct Round<'a> {
    egraph: &'a EGraph,
    sums: &'a BTreeMap<ClassId, Order>,
    /// When each load's result and each parameter of the loop's blocks is ready.
    given: HashMap<ClassId, u32>,
    /// The same for what is computed from them, and `None` for a value that no round
    /// changes.
    ready: HashMap<ClassId, Option<u32>>,
}

impl Round<'_> {
    fn at(&mut self, c: ClassId) -> Option<u32> {
        if c == ClassId::NONE {
            return None;
        }
        let c = self.egraph.find_immutable(c);
        if let Some(&at) = self.given.get(&c) {
            return Some(at);
        }
        if let Some(&at) = self.ready.get(&c) {
            return at;
        }
        // A merged class can hold a node over itself.
        self.ready.insert(c, None);
        let step = self.latency(c);
        let at = if let Some(Order { terms, .. }) = self.sums.get(&c) {
            let mut sum = self.at(terms[0].0);
            for &(term, _) in &terms[1..] {
                sum = self.at(term).max(sum).map(|at| at + step);
            }
            sum
        } else {
            let egraph = self.egraph;
            let forms = egraph.class(c).nodes.iter().map(|n| {
                let operands = n.children.iter().map(|&k| self.at(k));
                operands.max().flatten()
            });
            let operands = forms.min().flatten();
            // `(x + 4) + 4` becomes `x + 8`, so it is one step from `x`.
            let base = offset_base(egraph, c).map_or(operands, |base| self.at(base));
            base.map(|at| at + step)
        };
        self.ready.insert(c, at);
        at
    }

    /// Every value a round changes, with when it is ready.
    fn all(&self) -> HashMap<ClassId, u32> {
        let computed = self.ready.iter().filter_map(|(&c, &at)| Some((c, at?)));
        computed
            .chain(self.given.iter().map(|(&c, &at)| (c, at)))
            .collect()
    }

    fn latency(&self, c: ClassId) -> u32 {
        let nodes = &self.egraph.class(c).nodes;
        nodes.iter().map(|n| latency(&n.op)).min().unwrap_or(0)
    }
}

/// The value `c` is a constant away from, through as many additions as there are.
fn offset_base(egraph: &EGraph, c: ClassId) -> Option<ClassId> {
    let is_constant = |c| {
        egraph.get_constant(c).is_some()
            || single_node(egraph, c)
                .is_some_and(|n| matches!(n.op, Op::Pure(PureOp::Vec(VecOp::Const(_)))))
    };
    let mut base = None;
    let mut at = c;
    while let Some((sum, node)) = sum_of(egraph, at)
        && sum.sub.is_some()
        && is_constant(node.children[1])
    {
        at = egraph.find_immutable(node.children[0]);
        base = Some(at);
    }
    base
}

/// Counts the operations a round starts.
struct Work<'a> {
    round: &'a Round<'a>,
    seen: BTreeSet<ClassId>,
    count: u32,
}

impl Work<'_> {
    /// Counts what a round computes for `c`.
    fn value(&mut self, c: ClassId) {
        if let Some(c) = self.enter(c) {
            self.count += u32::from(self.round.latency(c) > 0);
            for node in &self.round.egraph.class(c).nodes {
                node.children.iter().for_each(|&k| self.value(k));
            }
        }
    }

    /// The same for an address, whose sum and scale are part of the access.
    fn address(&mut self, c: ClassId) {
        let parts = |op: &Op| {
            matches!(
                op,
                Op::Pure(
                    PureOp::Add | PureOp::Mul | PureOp::Shl | PureOp::Sext(_) | PureOp::Zext(_)
                )
            )
        };
        let egraph = self.round.egraph;
        if c != ClassId::NONE
            && let Some(node) = single_node(egraph, c)
            && parts(&node.op)
        {
            node.children.iter().for_each(|&k| self.address(k));
        } else {
            self.value(c);
        }
    }

    /// `c` where it is new and a round changes it.
    fn enter(&mut self, c: ClassId) -> Option<ClassId> {
        if c == ClassId::NONE {
            return None;
        }
        let c = self.round.egraph.find_immutable(c);
        let varies = matches!(self.round.ready.get(&c), Some(Some(_)));
        (varies && self.seen.insert(c)).then_some(c)
    }
}

/// Cycles from an operation's last operand to its result, and 0 for what emits nothing.
fn latency(op: &Op) -> u32 {
    let Op::Pure(op) = op else {
        return 0;
    };
    match op {
        PureOp::Zext(_)
        | PureOp::Trunc(_)
        | PureOp::Iconst(..)
        | PureOp::Fconst(..)
        | PureOp::Param(..)
        | PureOp::BlockParam(..)
        | PureOp::Proj0
        | PureOp::Proj1
        | PureOp::Vec(VecOp::Const(_) | VecOp::Twice | VecOp::LowHalf) => 0,
        PureOp::Mul | PureOp::BitScan(_) | PureOp::CountOnes => 3,
        PureOp::UDiv | PureOp::SDiv | PureOp::URem | PureOp::SRem | PureOp::Fdiv => 12,
        PureOp::Fsqrt => 20,
        PureOp::MulHi { .. }
        | PureOp::MulLow { .. }
        | PureOp::Lookup(_)
        | PureOp::Fadd
        | PureOp::Fsub
        | PureOp::Fmul
        | PureOp::IntToFloat(_)
        | PureOp::FloatToInt(_)
        | PureOp::FloatExt
        | PureOp::FloatTrunc => 4,
        PureOp::Vec(
            VecOp::Mul(_)
            | VecOp::MulEvenU32
            | VecOp::SumBytes
            | VecOp::SumWordPairs
            | VecOp::Splat(_)
            | VecOp::Insert0(_)
            | VecOp::Extract0(_)
            | VecOp::Float(..),
        ) => 3,
        _ => 1,
    }
}

/// Makes values again over the reordered sums.
struct Rebuild {
    sums: BTreeMap<ClassId, Order>,
    done: HashMap<ClassId, ClassId>,
}

impl Rebuild {
    fn value(&mut self, egraph: &mut EGraph, c: ClassId) -> ClassId {
        if c == ClassId::NONE {
            return c;
        }
        let c = egraph.find_immutable(c);
        if let Some(&done) = self.done.get(&c) {
            return done;
        }
        self.done.insert(c, c);
        // No sum that moves is under a value with several forms.
        let Some(node) = single_node(egraph, c).cloned() else {
            return c;
        };
        let rebuilt = if let Some(order) = self.sums.remove(&c) {
            let (sum, _) = sum_of(egraph, c).expect("a reordered sum is one");
            let mut joined: Option<(ClassId, bool)> = None;
            for (i, (term, minus)) in order.terms.into_iter().enumerate() {
                let term = (self.value(egraph, term), minus);
                joined = Some(match joined {
                    // The total the loop carries comes first: an SSE instruction writes
                    // over its first operand.
                    Some(so_far) if i >= order.early => sum.join(egraph, term, so_far),
                    Some(so_far) => sum.join(egraph, so_far, term),
                    None => term,
                });
            }
            let (class, minus) = joined.expect("a sum has terms");
            assert!(!minus, "a sum has a term that is not subtracted");
            class
        } else {
            let children = node
                .children
                .iter()
                .map(|&k| self.value(egraph, k))
                .collect();
            egraph.add(ENode {
                op: node.op,
                children,
            })
        };
        self.done.insert(c, rebuilt);
        rebuilt
    }
}

impl Sum {
    /// `a` and `b` together, each a value and whether it is subtracted.
    fn join(&self, egraph: &mut EGraph, a: (ClassId, bool), b: (ClassId, bool)) -> (ClassId, bool) {
        let (op, children, minus) = match (a.1, b.1) {
            (false, true) => (self.sub.as_ref(), [a.0, b.0], false),
            (true, false) => (self.sub.as_ref(), [b.0, a.0], false),
            (minus, _) => (Some(&self.add), [a.0, b.0], minus),
        };
        let op = op.expect("only a sum with a difference has a subtracted term");
        let class = egraph.add(ENode {
            op: Op::Pure(op.clone()),
            children: smallvec![children[0], children[1]],
        });
        (class, minus)
    }
}
