//! Block parameters that carry one value, removed before saturation.
//!
//! SSA construction creates a parameter for every variable live across an edge
//! and decides nothing about the values, so most parameters reconcile nothing:
//! a variable a loop never assigns is a parameter of its header, fed by the
//! value that entered the loop and by itself on the back edge, and of every
//! header nested inside it. A parameter whose incoming values are one value,
//! ignoring itself, *is* that value. When the value is a constant, the rules
//! then fold through it; when it is any other value, the parameter's uses name
//! it directly, and the loop no longer carries a copy of it in a parameter the
//! register allocator must keep in a register and the splitter cannot evict.
//!
//! # What it is not
//!
//! The *conditional* half of SCCP is missing: an edge a constant branch can
//! never take still contributes its argument, so a parameter two arms disagree
//! about survives even when one arm is unreachable. The blocks themselves do go
//! -- `dce`'s constant branch folding removes them -- but that runs after
//! extraction, too late to feed this.
//!
//! # Why this removes the parameter rather than merging it
//!
//! Merging the parameter's class with the value's is the obvious form and it
//! miscompiles. The merged class holds *both* `BlockParam(b, i)` and the
//! value's nodes, and [`super::cfg::resolve_block_param_vreg`] asks the target
//! block's own `BlockParam` first -- so a use inside the block reads the
//! parameter's register, whose phi copy on the edge sources that same merged
//! class and therefore copies the register from itself. The register holds
//! whatever it held before the copy.
//!
//! Removing the parameter from the block, from every incoming edge, and from the
//! e-graph leaves the class holding the value's nodes alone, so there is no
//! second answer for anything to prefer. That is also why the union is safe
//! here: the block's own uses still name the parameter's class, and after the
//! removal that class is the value's.
//!
//! # Why it runs before saturation
//!
//! The copies are the smaller half. What the removal buys is that the rules then
//! see a constant where they saw an opaque parameter, so `x * 3 + 1` behind a
//! parameter every arm passes `7` folds to `22` instead of being computed, and
//! that LICM sees a value carried unchanged through a loop as invariant. After
//! saturation there is nothing left to fold.
//!
//! # Why it needs no acceptance test
//!
//! [`super::phi_removal`] removes on the CFG and then checks its own result,
//! because the class it merges into may be one no block can re-emit -- a
//! `LoadResult` re-named where its emitter does not dominate mints a second
//! barrier instruction for one effectful op. This pass never needs a
//! re-emission: a constant is re-emittable anywhere at the cost of one
//! instruction, and any other value it renames to dominates every use it
//! renames (see `find_single_value_params`), so linearization finds it already
//! emitted. It also runs before extraction, so there are no schedules for it to
//! invalidate.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::EGraph;
use crate::ir::Type;
use crate::ir::effectful::BlockId;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};

use super::barrier::terminator_edges;
use super::cfg::{block_id_to_idx, keep_block_params};

/// What a parameter position the meet resolved stands for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Proved {
    Const(i64),
    /// Every value entering the position is this class.
    Copy(ClassId),
}

/// A parameter position the meet resolved, and the value it carries.
struct ProvedParam {
    block: BlockId,
    pidx: u32,
    value: Proved,
    ty: Type,
}

/// Remove every block parameter that carries one value, to a fixpoint.
///
/// Returns whether anything was removed, which is what tells the caller to
/// canonicalize the CFG's `ClassId`s and re-verify.
///
/// Iterating matters: the e-graph closes each union under congruence, so once
/// `p` is `x`, `p + 1` and `x + 1` are one class, and a parameter fed both
/// becomes one value. The number of parameters bounds the rounds -- each round
/// removes at least one -- so the loop needs no other cap.
pub(super) fn run_sccp(func: &mut Function, egraph: &mut EGraph) -> bool {
    let mut changed = false;
    loop {
        let found = find_single_value_params(func, egraph);
        if found.is_empty() {
            return changed;
        }
        apply(func, egraph, &found);
        changed = true;
    }
}

/// Every parameter position whose incoming values are one value, ignoring the
/// parameter itself.
///
/// This is Braun et al.'s trivial-phi removal (*Simple and Efficient
/// Construction of Static Single Assignment Form*, CC 2013, section 3.1) run
/// on the CFG: a parameter whose arguments, after dropping the ones that are
/// the parameter itself and seeing each argument through the replacements
/// already made, name exactly one value *is* that value; replacing it can make
/// another parameter trivial, so it repeats until nothing changes. That is what
/// reaches a loop nest. `n` in `a[i*n + k]` is a parameter of every enclosing
/// header, each fed by the next one out and by itself on its back edge; the
/// innermost is trivial once the next is replaced, and so on out to the value
/// that entered the nest.
///
/// A value is a constant, compared by value since the analysis can prove a
/// class constant without it holding an `Iconst` node, or a class. A parameter
/// that is a real merge is still one value to whoever it feeds: `q = phi(p, p)`
/// is `p` whatever `p` is.
///
/// Two positions naming one class are one value, so the arguments of every
/// position a class names are pooled and the class is replaced only when the
/// pool is one value.
///
/// # Why the replacement dominates its uses
///
/// In strict SSA every argument's definition dominates the edge it is passed
/// on, so a value passed on every edge into a block dominates the block. A
/// trivial parameter that is fed partly by itself is fed by one outside value
/// on every path that enters the cycle, and that value's definition dominates
/// the cycle's blocks by the same argument (Braun et al., Lemma 3.1). So the
/// uses the replacement renames are all dominated by the value they now name,
/// and linearization emits it where it always would have.
fn find_single_value_params(func: &Function, egraph: &EGraph) -> Vec<ProvedParam> {
    let mut params = parameters(func, egraph);
    // A class's slot in `params`, by class number.
    let mut slots: Vec<Option<usize>> = vec![None; egraph.classes.len()];
    for (slot, param) in params.iter().enumerate() {
        slots[param.class.0 as usize] = Some(slot);
    }
    let slot_of = |c: ClassId| slots[c.0 as usize];
    let resolve = |params: &[Param], c: ClassId| -> Proved {
        if let Some((k, _)) = egraph.get_constant(c) {
            return Proved::Const(k);
        }
        let mut value = Proved::Copy(c);
        while let Proved::Copy(c) = value
            && let Some(next) = slot_of(c).and_then(|slot| params[slot].replaced)
        {
            value = next;
        }
        value
    };

    // A worklist rather than rounds over every class: a class's pool changes
    // only when a class it names is replaced, or when one it names resolves
    // through a class just replaced, so those are the only classes worth
    // asking again. Rounds over every position made this pass a quarter of a
    // large compile, at 57 rounds of 13764 positions.
    //
    // `users[p]` is every parameter whose pool names `p`; `replaced_into[p]`
    // every parameter replaced by `p` directly, so a replacement can find the
    // ones that resolve through it.
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); params.len()];
    for (slot, param) in params.iter().enumerate() {
        for named in param.incoming.iter().filter_map(|&arg| slot_of(arg)) {
            users[named].push(slot);
        }
    }
    let mut replaced_into: Vec<Vec<usize>> = vec![Vec::new(); params.len()];
    let mut queued = vec![true; params.len()];
    let mut worklist: Vec<usize> = (0..params.len()).rev().collect();
    while let Some(slot) = worklist.pop() {
        queued[slot] = false;
        let param = &params[slot];
        if param.replaced.is_some() {
            continue;
        }
        let mut values = param
            .incoming
            .iter()
            .map(|&arg| resolve(&params, arg))
            .filter(|&value| value != Proved::Copy(param.class));
        let Some(only) = values.next() else {
            continue;
        };
        if values.any(|value| value != only) || !may_replace(egraph, param, only) {
            continue;
        }
        params[slot].replaced = Some(only);
        if let Proved::Copy(target) = only
            && let Some(target) = slot_of(target)
        {
            replaced_into[target].push(slot);
        }
        // Everything that resolved to this parameter now resolves to `only`, so
        // every pool naming one of them may have become a single value.
        let mut through = vec![slot];
        while let Some(p) = through.pop() {
            for &user in &users[p] {
                if params[user].replaced.is_none() && !queued[user] {
                    queued[user] = true;
                    worklist.push(user);
                }
            }
            through.extend(&replaced_into[p]);
        }
    }

    let mut found = Vec::new();
    for param in &params {
        // A class replaced by a class replaced later names the later value.
        let value = match param.replaced {
            Some(Proved::Copy(c)) => resolve(&params, c),
            Some(constant) => constant,
            None => continue,
        };
        found.extend(param.positions.iter().map(|&(block, pidx)| ProvedParam {
            block,
            pidx,
            value,
            ty: param.ty.clone(),
        }));
    }
    found
}

/// A class that block parameters name, and what reaches them.
struct Param {
    class: ClassId,
    ty: Type,
    positions: Vec<(BlockId, u32)>,
    /// Every argument passed to any of the positions.
    incoming: Vec<ClassId>,
    replaced: Option<Proved>,
}

/// Returns the parameters the pass may replace, in class order.
///
/// The entry block's are the function's own, which no edge supplies. A block
/// whose predecessors disagree about its arity is a broken CFG, not something to
/// repair here; `verify` is where that is reported.
fn parameters(func: &Function, egraph: &EGraph) -> Vec<Param> {
    let block_param_map = egraph.block_param_classes();
    let id_to_idx = block_id_to_idx(func);
    let mut incoming: Vec<Vec<Vec<ClassId>>> = func
        .blocks
        .iter()
        .map(|b| vec![Vec::new(); b.param_types.len()])
        .collect();
    let mut broken = vec![false; func.blocks.len()];
    for (target, args) in func
        .blocks
        .iter()
        .filter_map(|b| b.ops.last())
        .flat_map(terminator_edges)
    {
        let Some(&target) = id_to_idx.get(&target) else {
            continue;
        };
        let classes = args.expect_classes();
        broken[target] |= classes.len() != incoming[target].len();
        for (pool, &arg) in incoming[target].iter_mut().zip(classes) {
            pool.push(egraph.find_immutable(arg));
        }
    }

    // `None` for a class one of whose positions rules it out.
    let mut params: BTreeMap<ClassId, Option<Param>> = BTreeMap::new();
    for (idx, block) in func.blocks.iter().enumerate().skip(1) {
        for (pidx, ty) in block.param_types.iter().enumerate() {
            let position = (block.id, pidx as u32);
            let Some(&class) = block_param_map.get(&position) else {
                continue;
            };
            let class = egraph.find_immutable(class);
            let args = std::mem::take(&mut incoming[idx][pidx]);
            let param = params.entry(class).or_insert_with(|| {
                Some(Param {
                    class,
                    ty: ty.clone(),
                    positions: Vec::new(),
                    incoming: Vec::new(),
                    replaced: None,
                })
            });
            if broken[idx] || args.is_empty() {
                *param = None;
            }
            if let Some(param) = param {
                param.positions.push(position);
                param.incoming.extend(args);
            }
        }
    }
    params.into_values().flatten().collect()
}

/// Whether `param`'s class can become `value`.
///
/// `EGraph::merge` requires the two classes to agree on type; a constant is
/// minted at the parameter's own type.
///
/// A class holding anything besides parameters is more than a phi: the inliner
/// unions a call's result with the parameter the return value is passed to, so
/// the class holds a `CallResult` node too. Renaming it to another value would
/// put that node in the other value's class, where extraction may choose it in
/// blocks no call dominates. A constant is exempt: it costs nothing, so
/// extraction always chooses it.
fn may_replace(egraph: &EGraph, param: &Param, value: Proved) -> bool {
    match value {
        Proved::Const(_) => param.incoming.iter().all(|&arg| {
            egraph
                .get_constant(arg)
                .is_none_or(|(_, ty)| ty == param.ty)
        }),
        Proved::Copy(c) => {
            let nodes = &egraph.classes[param.class.0 as usize].nodes;
            egraph.classes[c.0 as usize].ty == param.ty
                && nodes
                    .iter()
                    .all(|n| matches!(n.op, Op::Pure(PureOp::BlockParam(..))))
        }
    }
}

/// Union each proved parameter with its value, then drop the position from the
/// block, from the `BlockParam` nodes, and from every incoming edge.
///
/// A constant is added rather than taken from a predecessor's argument class:
/// the analysis can prove a class constant without the class holding an
/// `Iconst` node, and extraction can only emit a node that exists.
fn apply(func: &mut Function, egraph: &mut EGraph, found: &[ProvedParam]) {
    let block_param_map = egraph.block_param_classes();
    egraph.under_rule("sccp", |egraph| {
        for p in found {
            let value = match p.value {
                Proved::Const(k) => egraph.add_op(PureOp::Iconst(k, p.ty.clone()), &[]),
                Proved::Copy(c) => c,
            };
            if let Some(&param) = block_param_map.get(&(p.block, p.pidx)) {
                egraph.merge(param, value);
            }
        }
        true
    });
    // Dropping the positions below files every node again under its merged class, which
    // is the rebuild these merges need.
    let mut dropped: BTreeMap<BlockId, BTreeSet<u32>> = BTreeMap::new();
    for p in found {
        dropped.entry(p.block).or_default().insert(p.pidx);
    }
    let id_to_idx = block_id_to_idx(func);
    let keep = dropped
        .into_iter()
        .map(|(block, dropped)| {
            let arity = func.blocks[id_to_idx[&block]].param_types.len() as u32;
            let kept = (0..arity).filter(|pidx| !dropped.contains(pidx));
            (block, kept.collect())
        })
        .collect();
    keep_block_params(func, egraph, &keep);
}
