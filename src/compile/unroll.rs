//! A short loop is replaced by one copy of its body per iteration.
//!
//! ```text
//! P: jump H(1, t0)                        P:  jump B1
//! H(s, t): branch s < 5 -> B, X           B1: ..; i + 1; ..; jump B2
//! B: ..; i + s; ..; jump H(s + 1, t')  => ..
//!                                         B4: ..; i + 4; ..; jump H(5, t4)
//!                                         H(s, t): jump X
//! ```
//!
//! The header stays, and what enters it is what the last iteration left. Every use of
//! its parameters after the loop is then right as it stands.
//!
//! # When it is worth it
//!
//! A copy costs code, and most loops that hold another gain nothing from knowing which
//! iteration they are in. The one that does has a loop inside that steps by the outer counter or
//! multiplies by it: `i = i + s`, `a[i * s]`. In a copy the stride is a constant, which
//! the vectorizer and the addressing modes need.
//!
//! An innermost loop is worth it where the loop around it holds no other. That one is
//! then flat, which is the shape the vectorizer takes, and the counter's own test and
//! step are gone from its body.
//!
//! # What it asks
//!
//! - The header only tests the counter, against a constant and from a constant, and is
//!   the only way out. At most [`MAX_TRIPS`] iterations run, or [`MAX_INNER_TRIPS`] of
//!   an innermost loop.
//! - One back edge, a jump.
//! - The copies hold no more than [`MAX_COPIED_OPS`] accesses, calls and branches,
//!   counting an innermost loop's computed values too.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::egraph::algebraic::eval_icmp;
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PureOp};

use super::barrier::terminator_edges;
use super::cfg::{block_id_to_idx, collect_block_roots};
use super::copy_loop::{
    MAX_COPIED_OPS, definitions, leaf, name_results, param, rebuild_op, retarget,
};
use super::dce::eliminate_unreachable_blocks;
use super::indvar::{
    entry_values, header_arg, header_edges, induction_vars, rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, detect_loops};

/// The most iterations of a loop that holds another that become copies.
const MAX_TRIPS: usize = 8;

/// The same for an innermost loop: the bits of a 16-bit word.
const MAX_INNER_TRIPS: usize = 16;

/// The most rounds of a loop whose choices are followed round by round.
const MAX_SPLIT_TRIPS: usize = 4096;

/// Which loops to take.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Take {
    /// Those that are worth their copies.
    Short,
    /// Those that run once, whose one copy costs nothing, and those that never run.
    AtMostOneRound,
    /// Innermost ones of any number of rounds, for [`super::split_rounds`], which makes one copy.
    Split,
}

/// Unrolls every loop that qualifies. Returns whether any did.
pub(super) fn run_unroll(func: &mut Function, egraph: &mut EGraph) -> bool {
    unroll(func, egraph, Take::Short)
}

/// Makes straight code of every innermost loop that is known to run once, and takes away every one
/// that is known not to run. The vectorizer leaves one of each of a loop over as many elements as a
/// vector has. Returns whether there was any.
pub(super) fn run_single_rounds(func: &mut Function, egraph: &mut EGraph) -> bool {
    unroll(func, egraph, Take::AtMostOneRound)
}

fn unroll(func: &mut Function, egraph: &mut EGraph, take: Take) -> bool {
    let mut changed = false;
    // The headers of the loops that were turned down.
    let mut refused: BTreeSet<BlockId> = BTreeSet::new();
    // Each round takes at most one loop out of a nest and copies only what is inside it.
    loop {
        let loops = detect_loops(func);
        // The blocks of the nests this round changed. The copies go after every block, so
        // the indices of the other nests hold.
        let mut stale: BTreeSet<usize> = BTreeSet::new();
        for outer in &loops {
            let header = func.blocks[outer.header_idx].id;
            if stale.contains(&outer.header_idx) || refused.contains(&header) {
                continue;
            }
            if let Some(plan) = plan(func, egraph, outer, &loops, take)
                && replace(func, egraph, outer, &plan).is_some()
            {
                // The answer for a loop depends on the ones around it and beside it.
                for &block in nest_around(outer, &loops) {
                    refused.remove(&func.blocks[block].id);
                    stale.insert(block);
                }
                crate::trace::fired(match take {
                    Take::Short => "unroll",
                    Take::AtMostOneRound | Take::Split => "single-round",
                });
                continue;
            }
            refused.insert(header);
        }
        if stale.is_empty() {
            return changed;
        }
        eliminate_unreachable_blocks(func);
        changed = true;
    }
}

/// The blocks of the largest loop that holds `inner`, which can be `inner` itself.
fn nest_around<'a>(inner: &LoopInfo, loops: &'a [LoopInfo]) -> &'a BTreeSet<usize> {
    let around = loops
        .iter()
        .filter(|l| l.body.contains(&inner.header_idx))
        .max_by_key(|l| l.body.len());
    &around.expect("a loop holds its own header").body
}

/// How a loop comes apart.
pub(super) struct Plan {
    pub counter: ClassId,
    /// The counter's value in each iteration.
    pub values: Vec<i64>,
    /// What the back edge passes for the counter.
    pub next: ClassId,
    /// The counter's value after the last iteration.
    pub left_at: i64,
    /// Where the header's branch goes into the body.
    inside: (BlockId, TermArgs),
    /// Where it leaves the loop.
    outside: (BlockId, TermArgs),
}

pub(super) fn plan(
    func: &Function,
    egraph: &EGraph,
    outer: &LoopInfo,
    loops: &[LoopInfo],
    take: Take,
) -> Option<Plan> {
    let inner: Vec<&LoopInfo> = loops
        .iter()
        .filter(|l| l.header_idx != outer.header_idx && outer.body.contains(&l.header_idx))
        .collect();
    let (&[latch], &[entry]) = (&outer.latches[..], &outer.entries[..]) else {
        return None;
    };
    if !matches!(func.blocks[latch].ops.last()?, EffectfulOp::Jump { .. }) {
        return None;
    }
    let max_trips = if take != Take::Short {
        if !inner.is_empty() {
            return None;
        }
        if take == Take::Split {
            MAX_SPLIT_TRIPS
        } else {
            1
        }
    } else if inner.is_empty() {
        if !flattens(outer, loops) {
            return None;
        }
        MAX_INNER_TRIPS
    } else {
        MAX_TRIPS
    };
    let header = &func.blocks[outer.header_idx];
    let [
        EffectfulOp::Branch {
            cond,
            cc,
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        },
    ] = &header.ops[..]
    else {
        return None;
    };
    let index = block_id_to_idx(func);
    let stays = |b: &BlockId| outer.body.contains(&index[b]);
    if !stays(bb_true) || stays(bb_false) {
        return None;
    }
    // No other way out, and every copy's size.
    let mut ops = 0;
    for &b in outer.body.iter().filter(|&&b| b != outer.header_idx) {
        let (last, effects) = func.blocks[b].ops.split_last()?;
        let edges = terminator_edges(last);
        if edges.is_empty() || !edges.iter().all(|(target, _)| stays(target)) {
            return None;
        }
        ops += effects.len() + usize::from(matches!(last, EffectfulOp::Branch { .. }));
    }

    let test = single_node(egraph, cond.class())?;
    if !matches!(test.op, Op::Pure(PureOp::Icmp(_))) {
        return None;
    }
    let [a, b] = [test.children[0], test.children[1]].map(|c| egraph.find_immutable(c));
    let iv = induction_vars(func, egraph, outer)
        .into_iter()
        .find(|iv| iv.step != 0 && (iv.class == a || iv.class == b))?;
    let next = header_arg(func, latch, header.id, iv.param_idx)?;
    if inner.is_empty() {
        ops += computed(func, egraph, outer, next)?;
    }
    let (first, ty) = egraph.get_constant(header_arg(func, entry, header.id, iv.param_idx)?)?;
    let limit = egraph.get_constant(if iv.class == a { b } else { a })?.0;
    let wrap = 64 - ty.bit_width();
    let copies = |rounds| if take == Take::Split { 1 } else { rounds };
    let mut values = Vec::new();
    let mut at = first;
    while if iv.class == a {
        eval_icmp(cc, at, limit)?
    } else {
        eval_icmp(cc, limit, at)?
    } {
        values.push(at);
        if values.len() > max_trips || copies(values.len()) * ops > MAX_COPIED_OPS {
            return None;
        }
        at = at.wrapping_add(iv.step) << wrap >> wrap;
    }
    let worth = inner.is_empty() || inner.iter().any(|l| scales(func, egraph, l, iv.class));
    if !worth || (values.is_empty() && take == Take::Short) {
        return None;
    }
    Some(Plan {
        counter: iv.class,
        values,
        next: egraph.find_immutable(next),
        left_at: at,
        inside: (*bb_true, true_args.clone()),
        outside: (*bb_false, false_args.clone()),
    })
}

/// Whether the loop around `inner` holds no other loop, and so none once `inner` is
/// unrolled.
fn flattens(inner: &LoopInfo, loops: &[LoopInfo]) -> bool {
    let holds =
        |l: &LoopInfo, m: &LoopInfo| l.header_idx != m.header_idx && l.body.contains(&m.header_idx);
    let around = loops
        .iter()
        .filter(|l| holds(l, inner))
        .min_by_key(|l| l.body.len());
    around.is_some_and(|l| loops.iter().filter(|m| holds(l, m)).count() == 1)
}

/// How many values one iteration computes that a copy still has to: neither `next`,
/// the counter's next value, nor the header's test of it.
fn computed(func: &Function, egraph: &EGraph, l: &LoopInfo, next: ClassId) -> Option<usize> {
    let own = definitions(func, egraph, &l.body)?;
    let mut seen = BTreeSet::from([egraph.find_immutable(next)]);
    let mut stack: Vec<ClassId> = l
        .body
        .iter()
        .filter(|&&b| b != l.header_idx)
        .flat_map(|&b| collect_block_roots(&func.blocks[b], egraph))
        .collect();
    let mut varies: HashMap<ClassId, bool> = HashMap::new();
    let mut count = 0;
    while let Some(c) = stack.pop() {
        if c == ClassId::NONE {
            continue;
        }
        let c = egraph.find_immutable(c);
        if !seen.insert(c) || own.contains(&c) || !reaches(egraph, c, &own, &mut varies) {
            continue;
        }
        count += 1;
        if let Some(node) = single_node(egraph, c) {
            stack.extend(node.children.iter().copied());
        }
    }
    Some(count)
}

/// Whether `c` is computed from a class of `own`.
fn reaches(
    egraph: &EGraph,
    c: ClassId,
    own: &BTreeSet<ClassId>,
    memo: &mut HashMap<ClassId, bool>,
) -> bool {
    if c == ClassId::NONE {
        return false;
    }
    let c = egraph.find_immutable(c);
    if own.contains(&c) {
        return true;
    }
    if let Some(&known) = memo.get(&c) {
        return known;
    }
    memo.insert(c, false);
    let found = single_node(egraph, c)
        .is_some_and(|n| n.children.iter().any(|&k| reaches(egraph, k, own, memo)));
    memo.insert(c, found);
    found
}

/// Whether `inner` steps a parameter by a function of `counter`, or multiplies
/// one of its own values by one.
fn scales(func: &Function, egraph: &EGraph, inner: &LoopInfo, counter: ClassId) -> bool {
    let header = &func.blocks[inner.header_idx];
    let Some(own) = definitions(func, egraph, &inner.body) else {
        return false;
    };
    let mut reads = Reads {
        egraph,
        counter,
        own: &own,
        memo: HashMap::new(),
    };
    let steps = inner.latches.iter().any(|&latch| {
        (0..header.param_types.len()).any(|i| {
            let param = egraph.block_param_class(header.id, i as u32);
            let next = header_arg(func, latch, header.id, i).and_then(|c| single_node(egraph, c));
            next.is_some_and(|n| {
                matches!(n.op, Op::Pure(PureOp::Add | PureOp::Sub))
                    && n.children
                        .iter()
                        .any(|&c| Some(egraph.find_immutable(c)) == param)
                    && n.children.iter().any(|&c| reads.of(c) == Read::COUNTER)
            })
        })
    });
    steps
        || inner.body.iter().any(|&b| {
            collect_block_roots(&func.blocks[b], egraph)
                .into_iter()
                .any(|root| reads.of(root).scaled)
        })
}

/// What a value is computed from.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Read {
    counter: bool,
    /// Something the inner loop defines.
    own: bool,
    /// Something else no copy knows.
    other: bool,
    /// Whether a product of the two is in it.
    scaled: bool,
}

impl Read {
    /// A value every copy knows, and each its own.
    const COUNTER: Read = Read {
        counter: true,
        own: false,
        other: false,
        scaled: false,
    };
}

struct Reads<'a> {
    egraph: &'a EGraph,
    counter: ClassId,
    own: &'a BTreeSet<ClassId>,
    memo: HashMap<ClassId, Read>,
}

impl Reads<'_> {
    fn of(&mut self, c: ClassId) -> Read {
        if c == ClassId::NONE {
            return Read::default();
        }
        let c = self.egraph.find_immutable(c);
        if c == self.counter {
            return Read::COUNTER;
        }
        if let Some(&known) = self.memo.get(&c) {
            return known;
        }
        let read = self.look(c);
        self.memo.insert(c, read);
        read
    }

    fn look(&mut self, c: ClassId) -> Read {
        let unknown = Read {
            other: true,
            ..Read::default()
        };
        if self.own.contains(&c) {
            return Read {
                own: true,
                ..Read::default()
            };
        }
        let egraph = self.egraph;
        if egraph.get_constant(c).is_some() {
            return Read::default();
        }
        let Some(node) = single_node(egraph, c) else {
            return unknown;
        };
        if node.children.is_empty() || node.op.is_barrier() {
            return unknown;
        }
        let of: Vec<Read> = node.children.iter().map(|&c| self.of(c)).collect();
        let product = matches!(node.op, Op::Pure(PureOp::Mul | PureOp::Shl))
            && of.contains(&Read::COUNTER)
            && of.iter().any(|r| r.own);
        Read {
            counter: of.iter().any(|r| r.counter),
            own: of.iter().any(|r| r.own),
            other: of.iter().any(|r| r.other),
            scaled: product || of.iter().any(|r| r.scaled),
        }
    }
}

/// Puts the copies in front of the header and takes its back edge away. `None`, before
/// any block changed, when a value cannot be rebuilt in a copy.
fn replace(func: &mut Function, egraph: &mut EGraph, outer: &LoopInfo, plan: &Plan) -> Option<()> {
    let defined = definitions(func, egraph, &outer.body)?;
    let edges = header_edges(func, egraph, outer)?;
    let mut entry = entry_values(func, egraph, outer, &edges)?;
    let header_id = func.blocks[outer.header_idx].id;
    let body: Vec<usize> = outer
        .body
        .iter()
        .copied()
        .filter(|&b| b != outer.header_idx)
        .collect();
    let counter_ty = egraph.class(plan.counter).ty.clone();

    let mut uid = egraph.fresh_effect_uid();
    let mut copies: Vec<BasicBlock> = Vec::new();
    // The jump into the first copy, and then the one out of each copy into the next.
    let mut first = None;
    let mut waiting: Option<usize> = None;
    let mut last_args = Vec::new();
    let after = plan.values.iter().skip(1).chain([&plan.left_at]);
    for (&value, &after) in plan.values.iter().zip(after) {
        let mut constant = |value| {
            let value = PureOp::Iconst(value, counter_ty.clone());
            leaf(egraph, Op::Pure(value))
        };
        entry.insert(plan.counter, constant(value));
        let mut names = entry.clone();
        // No rule folds the sum before the passes behind this one ask what it is.
        names.insert(plan.next, constant(after));
        let mut ids = BTreeMap::new();
        for &b in &body {
            let id = func.fresh_block_id();
            ids.insert(func.blocks[b].id, id);
            let params: Vec<(u32, ClassId)> = egraph.block_params_of(func.blocks[b].id).collect();
            for (i, class) in params {
                let ty = func.blocks[b].param_types[i as usize].clone();
                names.insert(class, param(egraph, id, i, ty));
            }
            name_results(egraph, &func.blocks[b], &mut uid, &mut names);
        }
        let mut memo = HashMap::new();
        let mut rebuild =
            |egraph: &mut EGraph, c| rebuild_at_entry(egraph, c, &names, &defined, &mut memo);

        let mut enter = EffectfulOp::Jump {
            target: ids[&plan.inside.0],
            args: plan.inside.1.clone(),
        };
        rebuild_op(egraph, &mut enter, &mut rebuild)?;
        match waiting {
            Some(at) => *copies[at].ops.last_mut()? = enter,
            None => first = Some(enter),
        }
        for &b in &body {
            let source = &func.blocks[b];
            let mut copy = BasicBlock::new(ids[&source.id], source.param_types.clone());
            copy.rare = source.rare;
            for op in &source.ops {
                let mut op = op.clone();
                rebuild_op(egraph, &mut op, &mut rebuild)?;
                copy.ops.push(op);
            }
            let end = copy.ops.last_mut()?;
            if let EffectfulOp::Jump { target, args } = end
                && *target == header_id
            {
                last_args = args.class_ids().collect();
                waiting = Some(copies.len());
            } else {
                retarget(end, &ids);
            }
            copies.push(copy);
        }
        for (i, &arg) in last_args.iter().enumerate() {
            if let Some(param) = egraph.block_param_class(header_id, i as u32) {
                entry.insert(param, egraph.find_immutable(arg));
            }
        }
    }

    // With no copy the header is entered as before.
    if let Some(first) = first {
        *func.blocks[edges.preheader_idx].ops.last_mut()? = first;
    }
    let (target, args) = plan.outside.clone();
    *func.blocks[outer.header_idx].ops.last_mut()? = EffectfulOp::Jump { target, args };
    func.blocks.extend(copies);
    if crate::trace::enabled_for("unroll", &func.name) {
        eprintln!(
            "[unroll] fn={}: b{header_id} for counters {:?}",
            func.name, plan.values
        );
    }
    Some(())
}
