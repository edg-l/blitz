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

use smallvec::smallvec;

use crate::egraph::EGraph;
use crate::egraph::enode::ENode;
use crate::ir::Type;
use crate::ir::effectful::BlockId;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};

use super::barrier::{terminator_edges, terminator_edges_mut};
use super::cfg::block_id_to_idx;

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
    let block_param_map = egraph.block_param_classes();
    let entry = func.blocks.first().map(|b| b.id);

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Value {
        Const(i64),
        Class(ClassId),
    }

    // The positions a class names, among the parameters the pass may replace:
    // every non-entry block's. The entry block's are the function's own; no
    // edge supplies them.
    let mut positions: BTreeMap<ClassId, Vec<(BlockId, u32)>> = BTreeMap::new();
    let mut param_ty: BTreeMap<ClassId, Type> = BTreeMap::new();
    for block in &func.blocks {
        if Some(block.id) == entry {
            continue;
        }
        for (pidx, ty) in block.param_types.iter().enumerate() {
            if let Some(&c) = block_param_map.get(&(block.id, pidx as u32)) {
                let c = egraph.find_immutable(c);
                positions
                    .entry(c)
                    .or_default()
                    .push((block.id, pidx as u32));
                param_ty.insert(c, ty.clone());
            }
        }
    }

    // Every argument each position receives. A block whose predecessors
    // disagree about its arity is a broken CFG, not something to repair here;
    // `verify` is where that is reported.
    let id_to_idx = block_id_to_idx(func);
    let mut incoming: BTreeMap<(BlockId, u32), Vec<ClassId>> = BTreeMap::new();
    let mut broken: BTreeSet<BlockId> = BTreeSet::new();
    for block in &func.blocks {
        let Some(term) = block.ops.last() else {
            continue;
        };
        for (target, args) in terminator_edges(term) {
            let classes = args.expect_classes();
            let arity = id_to_idx
                .get(&target)
                .map_or(0, |&i| func.blocks[i].param_types.len());
            if classes.len() != arity {
                broken.insert(target);
            }
            for (pidx, &arg) in classes.iter().enumerate() {
                incoming
                    .entry((target, pidx as u32))
                    .or_default()
                    .push(egraph.find_immutable(arg));
            }
        }
    }

    let mut replaced: BTreeMap<ClassId, Value> = BTreeMap::new();
    let resolve = |replaced: &BTreeMap<ClassId, Value>, c: ClassId| -> Value {
        if let Some((k, _)) = egraph.get_constant(c) {
            return Value::Const(k);
        }
        let mut v = Value::Class(c);
        while let Value::Class(c) = v
            && let Some(&next) = replaced.get(&c)
        {
            v = next;
        }
        v
    };

    // A worklist rather than rounds over every class: a class's pool changes
    // only when a class it names is replaced, or when one it names resolves
    // through a class just replaced, so those are the only classes worth
    // asking again. Rounds over every position made this pass a quarter of a
    // large compile, at 57 rounds of 13764 positions.
    //
    // `users[c]` is every class whose pool names `c`; `replaced_into[c]` every
    // class replaced by `c` directly, so a replacement can find the classes
    // that resolve through it.
    let eligible: Vec<ClassId> = positions
        .iter()
        .filter(|(_, at)| {
            !at.iter()
                .any(|pos| broken.contains(&pos.0) || !incoming.contains_key(pos))
        })
        .map(|(&class, _)| class)
        .collect();
    let mut users: BTreeMap<ClassId, Vec<ClassId>> = BTreeMap::new();
    for &class in &eligible {
        for pos in &positions[&class] {
            for &arg in &incoming[pos] {
                users.entry(arg).or_default().push(class);
            }
        }
    }
    let mut replaced_into: BTreeMap<ClassId, Vec<ClassId>> = BTreeMap::new();
    let mut queued: BTreeSet<ClassId> = eligible.iter().copied().collect();
    let mut worklist: Vec<ClassId> = eligible.iter().rev().copied().collect();
    while let Some(class) = worklist.pop() {
        queued.remove(&class);
        if replaced.contains_key(&class) {
            continue;
        }
        let at = &positions[&class];
        let mut values: BTreeSet<Value> = BTreeSet::new();
        for pos in at {
            for &arg in &incoming[pos] {
                values.insert(resolve(&replaced, arg));
            }
        }
        values.remove(&Value::Class(class));
        let Some(&only) = values.iter().next() else {
            continue;
        };
        if values.len() != 1 {
            continue;
        }
        // `EGraph::merge` requires the two classes to agree on type; a
        // constant is minted at the parameter's own type.
        // A class holding anything besides parameters is more than a phi:
        // the inliner unions a call's result with the parameter the return
        // value is passed to, so the class holds a `CallResult` node too.
        // Renaming it to another value would put that node in the other
        // value's class, where extraction may choose it in blocks no call
        // dominates. A constant is exempt: it costs nothing, so extraction
        // always chooses it.
        if matches!(only, Value::Class(_))
            && !egraph.classes[class.0 as usize]
                .nodes
                .iter()
                .all(|n| matches!(n.op, Op::Pure(PureOp::BlockParam(..))))
        {
            continue;
        }
        let ty = &param_ty[&class];
        let agrees = match only {
            Value::Const(_) => incoming[&at[0]]
                .iter()
                .all(|&a| egraph.get_constant(a).is_none_or(|(_, t)| &t == ty)),
            Value::Class(c) => &egraph.classes[c.0 as usize].ty == ty,
        };
        if !agrees {
            continue;
        }
        replaced.insert(class, only);
        if let Value::Class(target) = only {
            replaced_into.entry(target).or_default().push(class);
        }
        // Everything that resolved to `class` now resolves to `only`, so every
        // pool naming one of them may have become a single value.
        let mut through = vec![class];
        while let Some(c) = through.pop() {
            for &user in users.get(&c).into_iter().flatten() {
                if !replaced.contains_key(&user) && queued.insert(user) {
                    worklist.push(user);
                }
            }
            through.extend(replaced_into.get(&c).into_iter().flatten().copied());
        }
    }

    let mut found = Vec::new();
    for (&class, &value) in &replaced {
        // A class replaced by a class replaced later names the later value.
        let value = match value {
            Value::Class(c) => resolve(&replaced, c),
            konst => konst,
        };
        let proved = match value {
            Value::Const(k) => Proved::Const(k),
            Value::Class(c) => Proved::Copy(c),
        };
        for &(block, pidx) in &positions[&class] {
            found.push(ProvedParam {
                block,
                pidx,
                value: proved,
                ty: param_ty[&class].clone(),
            });
        }
    }
    found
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
                Proved::Const(k) => egraph.add(ENode {
                    op: Op::Pure(PureOp::Iconst(k, p.ty.clone())),
                    children: smallvec![],
                }),
                Proved::Copy(c) => c,
            };
            if let Some(&param) = block_param_map.get(&(p.block, p.pidx)) {
                egraph.merge(param, value);
            }
        }
        true
    });
    egraph.rebuild();

    // Which positions each touched block keeps, in its old numbering.
    let id_to_idx = block_id_to_idx(func);
    let mut keep: BTreeMap<BlockId, Vec<u32>> = BTreeMap::new();
    for p in found {
        keep.entry(p.block).or_insert_with(|| {
            let block = &func.blocks[id_to_idx[&p.block]];
            (0..block.param_types.len() as u32).collect()
        });
    }
    for p in found {
        keep.get_mut(&p.block)
            .expect("seeded above")
            .retain(|&pidx| pidx != p.pidx);
    }
    egraph.rewrite_block_params(&keep);

    for block in func.blocks.iter_mut() {
        if let Some(kept) = keep.get(&block.id) {
            let mut pidx = 0u32;
            block.param_types.retain(|_| {
                let keep_this = kept.contains(&pidx);
                pidx += 1;
                keep_this
            });
        }
        let Some(term) = block.ops.last_mut() else {
            continue;
        };
        for (target, args) in terminator_edges_mut(term) {
            let Some(kept) = keep.get(&target) else {
                continue;
            };
            let classes = args.expect_classes_mut();
            let mut pidx = 0u32;
            classes.retain(|_| {
                let keep_this = kept.contains(&pidx);
                pidx += 1;
                keep_this
            });
        }
    }
}
