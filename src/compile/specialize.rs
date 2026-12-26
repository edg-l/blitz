//! Loop specialization by state: a loop whose header carries a variable that
//! only ever holds a few constants gets one copy of its body per constant.
//!
//! ```text
//! H(s): if s == 0 { ..; s = 1 }        H0: ..; jump H1
//!       else if s == 1 { ..; s = 0 }   H1: ..; jump H0
//!       jump H(s)                 =>
//! ```
//!
//! # Why
//!
//! Every arm of a state machine knows the state it leaves behind, and the next
//! iteration asks again through a chain of branches on a value the last one
//! computed. In a copy of the body where the state is a constant the chain is
//! decided, and an arm jumps to the copy its new state names. The branches left
//! are the ones that read input, each with its own predictor history.
//!
//! # How
//!
//! A *state parameter* is a parameter of a loop block into which only
//! constants and other state parameters flow, the loop's entry edges included.
//! A copy of a block is named by the block and the value of every state
//! parameter in scope there, and only the copies some path reaches are made,
//! deciding the branches those values decide along the way.
//!
//! Copying whole iterations is what keeps this clear of SSA repair. The
//! in-scope state parameters of a block's dominators are in scope at the block
//! too, so a copy determines the one copy of each dominator that ran before it
//! in the same iteration, and a value a dominator defines is that copy's.
//! Values cross iterations through the header's parameters, which every copy
//! has. Only a value read after the loop has several definitions, and those
//! meet in the parameters of a new block in front of the first block after the
//! loop that every path to the read goes through ([`Exit`]).
//!
//! # What it refuses
//!
//! - A loop that is not innermost, or whose copies come to more than
//!   [`MAX_COPIED_OPS`] and to more than [`MAX_ADDED_OPS`] over the loop they replace.
//! - A machine whose copies form an irreducible loop, one entered at two
//!   places: every loop pass behind this one works on natural loops, so the
//!   copies would lose more than the branches they save.
//! - A value of the loop's read behind a `switch` after the loop, which passes
//!   no arguments.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::egraph::algebraic::eval_icmp;
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PureOp};

use super::barrier::{terminator_edges, terminator_edges_mut};
use super::cfg::{
    block_id_to_idx, compute_idom, compute_rpo, dominates, natural_loops, predecessor_indices,
    successor_indices,
};
use super::copy_loop::{MAX_COPIED_OPS, definitions, leaf, name_results, param, rebuild_op};
use super::indvar::{rebuild_at_entry, single_node};
use crate::egraph::algebraic::mask_to_type;
use crate::egraph::known_bits::type_mask;

/// How much larger than the loop its copies may be where they come to more than
/// [`MAX_COPIED_OPS`]. A machine with a state per arm sheds nearly as many tests as it
/// copies. A flag that decides one branch of a large body doubles it.
const MAX_ADDED_OPS: usize = MAX_COPIED_OPS / 2;

/// The value of every state parameter in scope at a point.
type Env = BTreeMap<ClassId, i64>;

/// A copy: the block's index in the original function, and the state it is for.
type Key = (usize, Env);

/// Specialize every innermost loop that qualifies. Returns whether any did.
pub(super) fn run_specialize(func: &mut Function, egraph: &mut EGraph) -> bool {
    let func_name = func.name.clone();
    let mut cfg = Cfg::new(func);
    let headers: Vec<BlockId> = cfg.loops.keys().map(|&h| func.blocks[h].id).collect();
    let mut changed = false;
    let refused = |id: BlockId, why: &str| {
        if crate::trace::enabled_for("specialize", &func_name) {
            tracing::debug!(target: "blitz::specialize", "block{id}: {why}");
        }
    };
    for id in headers {
        // Copying one loop renumbers the blocks, so the next is found by its id.
        let header = cfg.loops.keys().find(|&&h| func.blocks[h].id == id);
        let Some(&header) = header else { continue };
        let body = &cfg.loops[&header];
        if body.contains(&0)
            || body
                .iter()
                .any(|b| *b != header && cfg.loops.contains_key(b))
        {
            continue;
        }
        let plan = match plan(func, egraph, &cfg, header) {
            Ok(plan) => plan,
            Err(why) => {
                refused(id, &why);
                continue;
            }
        };
        let before = func.blocks.clone();
        let applied = apply(func, egraph, &plan).is_some();
        if !applied || !is_reducible(func) {
            refused(
                id,
                if applied {
                    "irreducible copies"
                } else {
                    "a value cannot be rebuilt"
                },
            );
            func.blocks = before;
            continue;
        }
        cfg = Cfg::new(func);
        changed = true;
    }
    changed
}

/// What the whole function's edges say, true until a loop is copied.
struct Cfg {
    loops: BTreeMap<usize, BTreeSet<usize>>,
    preds: Vec<super::cfg::BlockList>,
    idom: Vec<Option<usize>>,
    id_to_idx: BTreeMap<BlockId, usize>,
}

impl Cfg {
    fn new(func: &Function) -> Self {
        Cfg {
            loops: natural_loops(func),
            preds: predecessor_indices(func),
            idom: compute_idom(func, &compute_rpo(func)),
            id_to_idx: block_id_to_idx(func),
        }
    }
}

/// The copies to make of one loop.
struct Plan<'a> {
    header: usize,
    cfg: &'a Cfg,
    body: &'a BTreeSet<usize>,
    /// Each state parameter's class and the block it belongs to.
    state: BTreeMap<ClassId, usize>,
    copies: BTreeSet<Key>,
}

/// What a copy of `block` that ends in `term` counts towards the limit.
fn copied_ops(block: &BasicBlock, term: &EffectfulOp) -> usize {
    block.ops.len() - 1 + usize::from(matches!(term, EffectfulOp::Branch { .. }))
}

/// The copies to make of the loop at `header`, or why it is left alone.
fn plan<'a>(
    func: &Function,
    egraph: &EGraph,
    cfg: &'a Cfg,
    header: usize,
) -> Result<Plan<'a>, String> {
    const UNKNOWN: &str = "a state that is no constant";
    let (body, preds) = (&cfg.loops[&header], &cfg.preds);
    // Where each class is a parameter of a block of the loop's.
    let mut positions: BTreeMap<ClassId, Vec<(usize, u32)>> = BTreeMap::new();
    for &b in body {
        for (i, class) in egraph.block_params_of(func.blocks[b].id) {
            positions.entry(class).or_default().push((b, i));
        }
    }
    let state = (0..func.blocks[header].param_types.len() as u32)
        .filter_map(|i| egraph.block_param_class(func.blocks[header].id, i))
        .find_map(|p| {
            state_params(func, egraph, &positions, preds, p)
                .filter(|state| decides_a_branch(func, egraph, body, state))
        })
        .ok_or("no state that decides a branch")?;
    let mut plan = Plan {
        header,
        cfg,
        body,
        state,
        copies: BTreeSet::new(),
    };

    let id_to_idx = &cfg.id_to_idx;
    let mut work: Vec<Key> = Vec::new();
    for &p in preds[header].iter().filter(|p| !body.contains(p)) {
        for (target, args) in
            terminator_edges(func.blocks[p].ops.last().ok_or("an unfinished block")?)
        {
            if id_to_idx[&target] == header {
                work.push(
                    plan.enter(func, egraph, &Env::new(), header, args)
                        .ok_or(UNKNOWN)?,
                );
            }
        }
    }
    let original = body.iter().filter_map(|&b| {
        let block = &func.blocks[b];
        Some(copied_ops(block, block.ops.last()?))
    });
    let limit = MAX_COPIED_OPS.max(original.sum::<usize>() + MAX_ADDED_OPS);
    let mut ops = 0;
    while let Some(key) = work.pop() {
        if !plan.copies.insert(key.clone()) {
            continue;
        }
        let (block, env) = key;
        let term = decided(
            egraph,
            func.blocks[block].ops.last().ok_or("an unfinished block")?,
            &env,
        );
        // Copies for two states can go on to the same block, and only one may switch to it.
        if matches!(term, EffectfulOp::Switch { .. }) {
            return Err("a switch no state decides".into());
        }
        ops += copied_ops(&func.blocks[block], &term);
        if ops > limit {
            return Err(format!("the copies hold more than {limit} operations"));
        }
        for (target, args) in terminator_edges(&term) {
            let target = id_to_idx[&target];
            if body.contains(&target) {
                work.push(
                    plan.enter(func, egraph, &env, target, args)
                        .ok_or(UNKNOWN)?,
                );
            }
        }
    }
    Ok(plan)
}

impl Plan<'_> {
    /// `env` cut down to the state parameters in scope at `block`.
    fn in_scope(&self, env: &Env, block: usize) -> Env {
        env.iter()
            .filter(|(c, _)| dominates(self.state[c], block, &self.cfg.idom))
            .map(|(&c, &v)| (c, v))
            .collect()
    }

    /// The first block after the loop on every path to `b`, which is `b` or dominates it.
    /// `None` when `b` can be reached without going through the loop.
    fn first_after(&self, b: usize) -> Option<usize> {
        let mut first = b;
        loop {
            let above = self.cfg.idom[first]?;
            if self.body.contains(&above) {
                return Some(first);
            }
            if above == first {
                return None;
            }
            first = above;
        }
    }

    /// The copy of `target` an edge passing `args` from state `env` reaches.
    fn enter(
        &self,
        func: &Function,
        egraph: &EGraph,
        env: &Env,
        target: usize,
        args: &TermArgs,
    ) -> Option<Key> {
        let mut next = if target == self.header {
            Env::new()
        } else {
            self.in_scope(env, target)
        };
        let args: Vec<ClassId> = args.class_ids().collect();
        for (i, param) in egraph.block_params_of(func.blocks[target].id) {
            if self.state.contains_key(&param) {
                next.insert(param, value_of(egraph, *args.get(i as usize)?, env)?);
            }
        }
        Some((target, next))
    }
}

/// `p` and every parameter that flows into it, when nothing but constants flow
/// into any of them and `p` holds more than one.
fn state_params(
    func: &Function,
    egraph: &EGraph,
    positions: &BTreeMap<ClassId, Vec<(usize, u32)>>,
    preds: &[super::cfg::BlockList],
    p: ClassId,
) -> Option<BTreeMap<ClassId, usize>> {
    let mut state = BTreeMap::new();
    let mut values = BTreeSet::new();
    let mut work = vec![p];
    while let Some(class) = work.pop() {
        if state.contains_key(&class) {
            continue;
        }
        let &[(block, index)] = positions.get(&class)?.as_slice() else {
            return None;
        };
        state.insert(class, block);
        for &pred in &preds[block] {
            for (target, args) in terminator_edges(func.blocks[pred].ops.last()?) {
                if target != func.blocks[block].id {
                    continue;
                }
                let arg = egraph.find_immutable(args.class_ids().nth(index as usize)?);
                match egraph.get_constant(arg) {
                    Some((k, _)) => {
                        values.insert(k);
                    }
                    None => work.push(arg),
                }
            }
        }
    }
    (values.len() > 1).then_some(state)
}

/// Whether the loop branches on a state parameter against a constant.
fn decides_a_branch(
    func: &Function,
    egraph: &EGraph,
    body: &BTreeSet<usize>,
    state: &BTreeMap<ClassId, usize>,
) -> bool {
    // Which way it goes does not matter here, so any value stands for all.
    let any: Env = state.keys().map(|&c| (c, 0)).collect();
    body.iter().any(|&b| {
        func.blocks[b].ops.last().is_some_and(|term| {
            matches!(
                term,
                EffectfulOp::Branch { .. } | EffectfulOp::Switch { .. }
            ) && matches!(decided(egraph, term, &any), EffectfulOp::Jump { .. })
        })
    })
}

/// The value `c` has when `env` holds. Follows what [`FunctionBuilder::switch`] computes an
/// index with, and the step of a counter in a type narrower than `int`.
///
/// [`FunctionBuilder::switch`]: crate::ir::builder::FunctionBuilder::switch
pub(super) fn value_of(egraph: &EGraph, c: ClassId, env: &BTreeMap<ClassId, i64>) -> Option<i64> {
    let c = egraph.find_immutable(c);
    let known = egraph.get_constant(c).map(|(k, _)| k);
    known.or_else(|| env.get(&c).copied()).or_else(|| {
        let node = single_node(egraph, c)?;
        let operand = |i: usize| value_of(egraph, node.children[i], env);
        match &node.op {
            Op::Pure(PureOp::Sub) => {
                let difference = operand(0)?.wrapping_sub(operand(1)?);
                Some(mask_to_type(difference, &egraph.class(c).ty))
            }
            Op::Pure(PureOp::Add) => {
                let sum = operand(0)?.wrapping_add(operand(1)?);
                Some(mask_to_type(sum, &egraph.class(c).ty))
            }
            Op::Pure(PureOp::Trunc(to)) => Some(mask_to_type(operand(0)?, to)),
            Op::Pure(PureOp::Zext(_)) => {
                let from = &egraph.class(node.children[0]).ty;
                Some((operand(0)? as u64 & type_mask(from)) as i64)
            }
            _ => None,
        }
    })
}

/// `term`, or the jump it comes to when `env` decides its condition.
pub(super) fn decided(egraph: &EGraph, term: &EffectfulOp, env: &Env) -> EffectfulOp {
    if let EffectfulOp::Switch { index, targets, .. } = term
        && let Some(index) = value_of(egraph, index.class(), env)
        && let Some(&target) = targets.get(index as usize)
    {
        return EffectfulOp::Jump {
            target,
            args: TermArgs::default(),
        };
    }
    let EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        true_args,
        false_args,
        ..
    } = term
    else {
        return term.clone();
    };
    let taken = single_node(egraph, cond.class()).and_then(|node| match node.op {
        Op::Pure(PureOp::Icmp(_)) => eval_icmp(
            cc,
            value_of(egraph, node.children[0], env)?,
            value_of(egraph, node.children[1], env)?,
        ),
        _ => None,
    });
    match taken {
        Some(true) => EffectfulOp::Jump {
            target: *bb_true,
            args: true_args.clone(),
        },
        Some(false) => EffectfulOp::Jump {
            target: *bb_false,
            args: false_args.clone(),
        },
        None => term.clone(),
    }
}

/// Replace the loop with its copies. `None` when a value cannot be rebuilt in
/// one, which leaves `func.blocks` for the caller to restore.
fn apply(func: &mut Function, egraph: &mut EGraph, plan: &Plan) -> Option<()> {
    let id_to_idx = &plan.cfg.id_to_idx;
    let defined = definitions(func, egraph, plan.body)?;

    // The copies' names and what each defines, before any body that reads them.
    let mut ids: BTreeMap<&Key, BlockId> = BTreeMap::new();
    let mut own: BTreeMap<&Key, BTreeMap<ClassId, ClassId>> = BTreeMap::new();
    let mut uid = egraph.fresh_effect_uid();
    for key in &plan.copies {
        let (block, env) = key;
        let id = func.fresh_block_id();
        ids.insert(key, id);
        let mut map = BTreeMap::new();
        let params: Vec<(u32, ClassId)> = egraph.block_params_of(func.blocks[*block].id).collect();
        for (i, class) in params {
            let ty = func.blocks[*block].param_types[i as usize].clone();
            // The position stays in the copy, fed one constant by every edge,
            // which is what SCCP removes.
            let own = param(egraph, id, i, ty.clone());
            let value = match env.get(&class) {
                Some(&k) => leaf(egraph, Op::Pure(PureOp::Iconst(k, ty))),
                None => own,
            };
            map.insert(class, value);
        }
        name_results(egraph, &func.blocks[*block], &mut uid, &mut map);
        own.insert(key, map);
    }

    let exits = exits(func, egraph, plan, &defined)?;

    let mut copies: Vec<BasicBlock> = Vec::new();
    for key in &plan.copies {
        let (block, env) = key;
        let mut scope = BTreeMap::new();
        let mut at = Some(*block);
        while let Some(d) = at {
            scope.extend(own.get(&(d, plan.in_scope(env, d)))?);
            at = (d != plan.header).then(|| plan.cfg.idom[d]).flatten();
        }
        let mut memo = HashMap::new();
        let mut rebuild = |egraph: &mut EGraph, c: ClassId| {
            rebuild_at_entry(egraph, c, &scope, &defined, &mut memo)
        };

        let source = &func.blocks[*block];
        let (term, effects) = source.ops.split_last()?;
        let mut copy = BasicBlock::new(ids[key], source.param_types.clone());
        for op in effects {
            let mut op = op.clone();
            rebuild_op(egraph, &mut op, &mut rebuild)?;
            copy.ops.push(op);
        }

        let mut term = decided(egraph, term, env);
        let targets = terminator_edges(&term)
            .into_iter()
            .map(|(target, args)| {
                let t = id_to_idx[&target];
                if plan.body.contains(&t) {
                    let next = plan.enter(func, egraph, env, t, args)?;
                    ids.get(&next).copied()
                } else {
                    Some(exits.get(&t).map_or(target, |exit| exit.block.id))
                }
            })
            .collect::<Option<Vec<BlockId>>>()?;
        pass_live(&mut term, id_to_idx, &exits)?;
        rebuild_op(egraph, &mut term, &mut rebuild)?;
        retarget(&mut term, &targets);
        copy.ops.push(term);
        copies.push(copy);
    }

    // Outside the loop, an entry edge reaches the copy for the state it passes, an edge to an
    // exit passes what is live there, and a value of the loop's is its exit's parameter for it.
    for b in (0..func.blocks.len()).filter(|b| !plan.body.contains(b)) {
        let term = func.blocks[b].ops.last()?;
        let targets = terminator_edges(term)
            .into_iter()
            .map(|(target, args)| {
                let t = id_to_idx[&target];
                if t == plan.header {
                    let entered = plan.enter(func, egraph, &Env::new(), t, args)?;
                    return ids.get(&entered).copied();
                }
                Some(exits.get(&t).map_or(target, |exit| exit.block.id))
            })
            .collect::<Option<Vec<BlockId>>>()?;
        let term = func.blocks[b].ops.last_mut()?;
        pass_live(term, id_to_idx, &exits)?;
        if let Some(exit) = plan.first_after(b).and_then(|first| exits.get(&first)) {
            let mut memo = HashMap::new();
            for op in &mut func.blocks[b].ops {
                rebuild_op(egraph, op, &mut |egraph, c| {
                    if !reaches(egraph, c, &exit.live) {
                        return Some(c);
                    }
                    rebuild_at_entry(egraph, c, &exit.live, &defined, &mut memo)
                })?;
            }
        }
        retarget(func.blocks[b].ops.last_mut()?, &targets);
    }

    let mut index = 0;
    func.blocks.retain(|_| {
        index += 1;
        !plan.body.contains(&(index - 1))
    });
    func.blocks.extend(copies);
    func.blocks
        .extend(exits.into_values().map(|exit| exit.block));
    Some(())
}

/// Where the loop's values are renamed after it: a new block in front of one of the
/// function's, which every edge to that one goes through.
struct Exit {
    block: BasicBlock,
    /// The new block's parameter for each of the loop's values read from there on.
    live: BTreeMap<ClassId, ClassId>,
}

/// The exits, by the block each stands in front of.
///
/// `None` when a `switch` leads to one, since it passes no arguments.
fn exits(
    func: &mut Function,
    egraph: &mut EGraph,
    plan: &Plan,
    defined: &BTreeSet<ClassId>,
) -> Option<BTreeMap<usize, Exit>> {
    let mut live: BTreeMap<usize, BTreeSet<ClassId>> = BTreeMap::new();
    let mut work: Vec<(usize, BTreeSet<ClassId>)> = Vec::new();
    for (b, block) in func.blocks.iter().enumerate() {
        if plan.body.contains(&b) {
            continue;
        }
        let mut read = BTreeSet::new();
        for op in &block.ops {
            op.for_each_class_id(|c| collect_reached(egraph, c, defined, &mut read));
        }
        if !read.is_empty() {
            work.push((plan.first_after(b)?, read));
        }
    }
    // A block that leads to an exit from outside the loop passes the values on, and so reads them.
    while let Some((first, read)) = work.pop() {
        let known = live.entry(first).or_default();
        let new: BTreeSet<ClassId> = read.difference(known).copied().collect();
        if new.is_empty() {
            continue;
        }
        known.extend(&new);
        for &pred in &plan.cfg.preds[first] {
            if matches!(func.blocks[pred].ops.last()?, EffectfulOp::Switch { .. }) {
                return None;
            }
            if !plan.body.contains(&pred) {
                work.push((plan.first_after(pred)?, new.clone()));
            }
        }
    }

    let exits = live.into_iter().map(|(target, live)| {
        let id = func.fresh_block_id();
        let passed = func.blocks[target].param_types.len();
        let mut types = func.blocks[target].param_types.clone();
        types.extend(live.iter().map(|&c| egraph.class(c).ty.clone()));
        let params: Vec<ClassId> = types
            .iter()
            .enumerate()
            .map(|(i, ty)| param(egraph, id, i as u32, ty.clone()))
            .collect();
        let mut block = BasicBlock::new(id, types);
        block.ops.push(EffectfulOp::Jump {
            target: func.blocks[target].id,
            args: TermArgs::classes(params[..passed].iter().copied()),
        });
        let live = live.into_iter().zip(params[passed..].iter().copied());
        let live = live.collect();
        (target, Exit { block, live })
    });
    Some(exits.collect())
}

/// Adds what is live at each exit to the arguments `term` passes there. `None` when it is a
/// `switch`, which passes none.
fn pass_live(
    term: &mut EffectfulOp,
    id_to_idx: &BTreeMap<BlockId, usize>,
    exits: &BTreeMap<usize, Exit>,
) -> Option<()> {
    if matches!(term, EffectfulOp::Switch { .. }) {
        let leads_to_exit = terminator_edges(term)
            .iter()
            .any(|(target, _)| exits.contains_key(&id_to_idx[target]));
        return (!leads_to_exit).then_some(());
    }
    for (target, args) in terminator_edges_mut(term) {
        if let Some(exit) = exits.get(&id_to_idx[&target]) {
            args.expect_classes_mut().extend(exit.live.keys());
        }
    }
    Some(())
}

/// Add to `found` every class of `defined` that `c` is computed from.
fn collect_reached(
    egraph: &EGraph,
    c: ClassId,
    defined: &BTreeSet<ClassId>,
    found: &mut BTreeSet<ClassId>,
) {
    let mut seen = BTreeSet::new();
    let mut stack = vec![c];
    while let Some(c) = stack.pop() {
        if c == ClassId::NONE {
            continue;
        }
        let c = egraph.find_immutable(c);
        if !seen.insert(c) {
            continue;
        }
        if defined.contains(&c) {
            found.insert(c);
            continue;
        }
        stack.extend(
            egraph
                .class(c)
                .nodes
                .iter()
                .flat_map(|n| n.children.iter().copied()),
        );
    }
}

fn reaches(egraph: &EGraph, c: ClassId, live: &BTreeMap<ClassId, ClassId>) -> bool {
    let mut found = BTreeSet::new();
    collect_reached(egraph, c, &live.keys().copied().collect(), &mut found);
    !found.is_empty()
}

fn retarget(term: &mut EffectfulOp, targets: &[BlockId]) {
    match (term, targets) {
        (EffectfulOp::Jump { target, .. }, &[to]) => *target = to,
        (
            EffectfulOp::Branch {
                bb_true, bb_false, ..
            },
            &[t, f],
        ) => (*bb_true, *bb_false) = (t, f),
        _ => {}
    }
}

/// Whether every cycle is entered at one block: each edge that goes backward in
/// reverse postorder goes to a block that dominates its source.
fn is_reducible(func: &Function) -> bool {
    let rpo = compute_rpo(func);
    let idom = compute_idom(func, &rpo);
    let mut position = vec![0; func.blocks.len()];
    for (i, &b) in rpo.iter().enumerate() {
        position[b] = i;
    }
    successor_indices(func)
        .iter()
        .enumerate()
        .all(|(from, targets)| {
            targets
                .iter()
                .all(|&to| position[to] > position[from] || dominates(to, from, &idom))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::{FunctionBuilder, Value};
    use crate::ir::condcode::CondCode;
    use crate::ir::types::Type;

    /// A loop of two states, each arm naming the other, returning its counter:
    ///
    /// ```text
    /// H(s, i): branch i < p0 -> B, X;  B: <padding>; branch s == 0 -> P, Q
    /// P: jump H(1, i + 1);  Q: jump H(0, i + 1);  X: ret i
    /// ```
    ///
    /// Entered in state 0, or in either state when `two_entries` is set.
    /// `padding` counts the stores in `B`, which every state runs.
    fn toggle(two_entries: bool, padding: usize) -> (Function, EGraph) {
        let mut b = FunctionBuilder::new("t", &[Type::I64, Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let zero = b.iconst(0, Type::I64);
        let one = b.iconst(1, Type::I64);
        let (header, hp) = b.create_block_with_params(&[Type::I64, Type::I64]);
        let body = b.create_block();
        let (even, odd) = (b.create_block(), b.create_block());
        let exit = b.create_block();
        if two_entries {
            let (l, r) = (b.create_block(), b.create_block());
            let cond = b.icmp(CondCode::Sgt, p[0], one);
            b.branch(cond, l, r, &[], &[]);
            b.set_block(l);
            b.jump(header, &[zero, zero]);
            b.set_block(r);
            b.jump(header, &[one, zero]);
        } else {
            b.jump(header, &[zero, zero]);
        }
        b.set_block(header);
        let more = b.icmp(CondCode::Slt, hp[1], p[0]);
        b.branch(more, body, exit, &[], &[]);
        b.set_block(body);
        for _ in 0..padding {
            b.store(p[1], hp[1]);
        }
        let is_even = b.icmp(CondCode::Eq, hp[0], zero);
        b.branch(is_even, even, odd, &[], &[]);
        let step = |b: &mut FunctionBuilder, state: Value| {
            let next = b.add(hp[1], one);
            b.jump(header, &[state, next]);
        };
        b.set_block(even);
        step(&mut b, one);
        b.set_block(odd);
        step(&mut b, zero);
        b.set_block(exit);
        b.ret(Some(hp[1]));
        let mut func = b.finalize().expect("toggle");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        (func, egraph)
    }

    /// The branches some path from the entry reaches.
    fn live_branches(func: &Function) -> usize {
        compute_rpo(func)
            .into_iter()
            .filter(|&b| matches!(func.blocks[b].ops.last(), Some(EffectfulOp::Branch { .. })))
            .count()
    }

    #[test]
    fn each_state_gets_a_copy_with_its_branch_decided() {
        let (mut func, mut egraph) = toggle(false, 1);
        assert_eq!(live_branches(&func), 2);
        assert!(run_specialize(&mut func, &mut egraph));
        // The bound test in each of the two copies, and no test of the state.
        assert_eq!(live_branches(&func), 2);
        let rets = |func: &Function| {
            compute_rpo(func)
                .into_iter()
                .filter_map(|b| match func.blocks[b].ops.last() {
                    Some(EffectfulOp::Ret { vals, .. }) => Some(!vals.is_empty()),
                    _ => None,
                })
                .count()
        };
        assert_eq!(rets(&func), 1, "both copies leave for the one exit");
    }

    #[test]
    fn a_loop_entered_in_two_states_is_left_alone() {
        let (mut func, mut egraph) = toggle(true, 1);
        let blocks = func.blocks.len();
        assert!(!run_specialize(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), blocks);
    }

    #[test]
    fn a_body_over_the_size_limit_is_left_alone() {
        let (mut func, mut egraph) = toggle(false, MAX_COPIED_OPS);
        assert!(!run_specialize(&mut func, &mut egraph));
    }
}
