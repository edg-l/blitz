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
//! meet in the parameters of a new block on each way out ([`Exit`]).
//!
//! # What it refuses
//!
//! - A loop that is not innermost, or whose copies come to more than
//!   [`MAX_CLONED_OPS`].
//! - A machine whose copies form an irreducible loop, one entered at two
//!   places: every loop pass behind this one works on natural loops, so the
//!   copies would lose more than the branches they save.
//! - A value of the loop's read where two ways out have already met.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::algebraic::eval_icmp;
use crate::egraph::{EGraph, ENode};
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;

use super::barrier::{terminator_edges, terminator_edges_mut};
use super::cfg::{
    block_id_to_idx, compute_idom, compute_rpo, dominates, natural_loops, predecessor_indices,
    successor_indices,
};
use super::indvar::{rebuild_at_entry, single_node};

/// The most memory accesses, calls and branches the copies of one loop may
/// hold. Jumps are free: they lay out as fallthroughs or merge into the branch
/// before them.
const MAX_CLONED_OPS: usize = 64;

/// The value of every state parameter in scope at a point.
type Env = BTreeMap<ClassId, i64>;

/// A copy: the block's index in the original function, and the state it is for.
type Key = (usize, Env);

/// Specialize every innermost loop that qualifies. Returns whether any did.
pub(super) fn run_specialize(func: &mut Function, egraph: &mut EGraph) -> bool {
    let mut cfg = Cfg::new(func);
    let headers: Vec<BlockId> = cfg.loops.keys().map(|&h| func.blocks[h].id).collect();
    let mut changed = false;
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
        let Some(plan) = plan(func, egraph, &cfg, header) else {
            continue;
        };
        let before = func.blocks.clone();
        if apply(func, egraph, &plan).is_none() || !is_reducible(func) {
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
    preds: Vec<Vec<usize>>,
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

fn plan<'a>(func: &Function, egraph: &EGraph, cfg: &'a Cfg, header: usize) -> Option<Plan<'a>> {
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
        })?;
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
        for (target, args) in terminator_edges(func.blocks[p].ops.last()?) {
            if id_to_idx[&target] == header {
                work.push(plan.enter(func, egraph, &Env::new(), header, args)?);
            }
        }
    }
    let mut ops = 0;
    while let Some(key) = work.pop() {
        if !plan.copies.insert(key.clone()) {
            continue;
        }
        let (block, env) = key;
        let term = decided(egraph, func.blocks[block].ops.last()?, &env);
        ops += func.blocks[block].ops.len() - 1;
        ops += usize::from(matches!(term, EffectfulOp::Branch { .. }));
        if ops > MAX_CLONED_OPS {
            return None;
        }
        for (target, args) in terminator_edges(&term) {
            let target = id_to_idx[&target];
            if body.contains(&target) {
                work.push(plan.enter(func, egraph, &env, target, args)?);
            }
        }
    }
    Some(plan)
}

impl Plan<'_> {
    /// `env` cut down to the state parameters in scope at `block`.
    fn in_scope(&self, env: &Env, block: usize) -> Env {
        env.iter()
            .filter(|(c, _)| dominates(self.state[c], block, &self.cfg.idom))
            .map(|(&c, &v)| (c, v))
            .collect()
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
    preds: &[Vec<usize>],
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
            matches!(term, EffectfulOp::Branch { .. })
                && matches!(decided(egraph, term, &any), EffectfulOp::Jump { .. })
        })
    })
}

fn value_of(egraph: &EGraph, c: ClassId, env: &Env) -> Option<i64> {
    let c = egraph.find_immutable(c);
    egraph
        .get_constant(c)
        .map(|(k, _)| k)
        .or_else(|| env.get(&c).copied())
}

/// `term`, or the jump it comes to when `env` decides its condition.
fn decided(egraph: &EGraph, term: &EffectfulOp, env: &Env) -> EffectfulOp {
    let EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        true_args,
        false_args,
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
        for op in &func.blocks[*block].ops {
            let (results, is_load) = match op {
                EffectfulOp::Load { result, .. } => (vec![result.class()], true),
                EffectfulOp::Call { results, .. } => {
                    (results.iter().map(|r| r.class()).collect(), false)
                }
                _ => continue,
            };
            for class in results {
                let class = egraph.find_immutable(class);
                let ty = egraph.class(class).ty.clone();
                let op = if is_load {
                    PseudoOp::LoadResult(uid, ty)
                } else {
                    PseudoOp::CallResult(uid, ty)
                };
                uid += 1;
                map.insert(class, leaf(egraph, Op::Pseudo(op)));
            }
        }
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
        for (target, args) in terminator_edges_mut(&mut term) {
            if let Some(exit) = exits.get(&id_to_idx[&target]) {
                args.expect_classes_mut().extend(exit.live.keys());
            }
        }
        rebuild_op(egraph, &mut term, &mut rebuild)?;
        retarget(&mut term, &targets);
        copy.ops.push(term);
        copies.push(copy);
    }

    // After the loop, a value of the loop's is its exit's parameter for it.
    for (&target, exit) in &exits {
        let mut memo = HashMap::new();
        for b in (0..func.blocks.len()).filter(|b| !plan.body.contains(b)) {
            if !dominates(target, b, &plan.cfg.idom) {
                continue;
            }
            for op in &mut func.blocks[b].ops {
                rebuild_op(egraph, op, &mut |egraph, c| {
                    if !reaches(egraph, c, &exit.live) {
                        return Some(c);
                    }
                    rebuild_at_entry(egraph, c, &exit.live, &defined, &mut memo)
                })?;
            }
        }
    }
    // Before it, an entry edge reaches the copy for the state it passes.
    for b in 0..func.blocks.len() {
        if plan.body.contains(&b) {
            continue;
        }
        let term = func.blocks[b].ops.last()?;
        let targets = terminator_edges(term)
            .into_iter()
            .map(|(target, args)| {
                if id_to_idx[&target] != plan.header {
                    return Some(target);
                }
                let entered = plan.enter(func, egraph, &Env::new(), plan.header, args)?;
                ids.get(&entered).copied()
            })
            .collect::<Option<Vec<BlockId>>>()?;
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

/// One way out of the loop: the block every copy leaves for it through, and
/// what the loop's values are called from there on.
struct Exit {
    block: BasicBlock,
    live: BTreeMap<ClassId, ClassId>,
}

/// The ways out behind which a value the loop defines is read, by the block
/// each leaves for.
///
/// `None` when one is read where no single way out dominates: the copies'
/// definitions would have to meet again wherever the ways out do.
fn exits(
    func: &mut Function,
    egraph: &mut EGraph,
    plan: &Plan,
    defined: &BTreeSet<ClassId>,
) -> Option<BTreeMap<usize, Exit>> {
    // Entered from the loop alone, so what the block's new parameters carry in
    // is the whole of what reaches it.
    let preds = &plan.cfg.preds;
    let targets: Vec<usize> = (0..func.blocks.len())
        .filter(|b| !plan.body.contains(b) && !preds[*b].is_empty())
        .filter(|&b| preds[b].iter().all(|p| plan.body.contains(p)))
        .collect();

    let mut live: BTreeMap<usize, BTreeSet<ClassId>> = BTreeMap::new();
    for (b, block) in func.blocks.iter().enumerate() {
        if plan.body.contains(&b) {
            continue;
        }
        let mut read = BTreeSet::new();
        for op in &block.ops {
            op.for_each_class_id(|c| collect_reached(egraph, c, defined, &mut read));
        }
        if read.is_empty() {
            continue;
        }
        let &target = targets.iter().find(|&&t| dominates(t, b, &plan.cfg.idom))?;
        live.entry(target).or_default().extend(read);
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

/// Every class a block of the loop defines, or `None` when two define the same
/// one: a copy could not tell whose it reads.
fn definitions(
    func: &Function,
    egraph: &EGraph,
    body: &BTreeSet<usize>,
) -> Option<BTreeSet<ClassId>> {
    let mut defined = BTreeSet::new();
    let mut define = |c: ClassId| defined.insert(egraph.find_immutable(c));
    for &b in body {
        let block = &func.blocks[b];
        let fresh = egraph.block_params_of(block.id).all(|(_, c)| define(c))
            && block.ops.iter().all(|op| match op {
                EffectfulOp::Load { result, .. } => define(result.class()),
                EffectfulOp::Call { results, .. } => results.iter().all(|r| define(r.class())),
                _ => true,
            });
        if !fresh {
            return None;
        }
    }
    Some(defined)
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

fn rebuild_op(
    egraph: &mut EGraph,
    op: &mut EffectfulOp,
    rebuild: &mut impl FnMut(&mut EGraph, ClassId) -> Option<ClassId>,
) -> Option<()> {
    let mut ok = true;
    op.for_each_class_id_mut(|c| {
        if *c == ClassId::NONE || !ok {
            return;
        }
        match rebuild(egraph, *c) {
            Some(rebuilt) => *c = rebuilt,
            None => ok = false,
        }
    });
    ok.then_some(())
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

fn leaf(egraph: &mut EGraph, op: Op) -> ClassId {
    egraph.add(ENode {
        op,
        children: smallvec![],
    })
}

fn param(egraph: &mut EGraph, block: BlockId, index: u32, ty: Type) -> ClassId {
    leaf(egraph, Op::Pure(PureOp::BlockParam(block, index, ty)))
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

    /// A loop of two states, each arm naming the other, returning its counter:
    ///
    /// ```text
    /// H(s, i): branch i < p0 -> B, X;  B: branch s == 0 -> P, Q
    /// P: <padding>; jump H(1, i + 1);  Q: jump H(0, i + 1);  X: ret i
    /// ```
    ///
    /// Entered in state 0, or in either state when `two_entries` is set.
    /// `padding` counts the stores in `P`.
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
        let is_even = b.icmp(CondCode::Eq, hp[0], zero);
        b.branch(is_even, even, odd, &[], &[]);
        let step = |b: &mut FunctionBuilder, state: Value| {
            let next = b.add(hp[1], one);
            b.jump(header, &[state, next]);
        };
        b.set_block(even);
        for _ in 0..padding {
            b.store(p[1], hp[1]);
        }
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
                    Some(EffectfulOp::Ret { val }) => Some(val.is_some()),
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
        let (mut func, mut egraph) = toggle(false, MAX_CLONED_OPS + 1);
        assert!(!run_specialize(&mut func, &mut egraph));
    }
}
