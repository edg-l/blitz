//! Induction variables and the shape of a loop's edges.
//!
//! What a pass has to know before it can rewrite a loop: which of the header's
//! parameters the loop advances and by how much, which predecessor is outside
//! it, what each parameter is on entry, and how far an address moves per
//! iteration. Strength reduction asks all of it, and so does anything that
//! rewrites a loop body -- the analysis is a property of the loop rather than
//! of what any one pass does with it.
//!
//! Everything here reads `PureOp`s. These passes run before saturation, so an
//! index is still an `Add` of an `Iconst` rather than an `x86_add_imm`, and a
//! byte address is still a `Mul` by one that nothing has folded.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::known_bits::KnownBits;
use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};

use super::cfg::{block_id_to_idx, predecessor_indices};
use super::licm::{LoopInfo, detect_loops, insert_preheader};

/// A header parameter the loop advances by a constant.
pub(super) struct InductionVar {
    /// The `BlockParam` class, canonical.
    pub class: ClassId,
    pub step: i64,
}
/// The loop's edges into its header, split by which side of the back edge they
/// are on.
pub(super) struct HeaderEdges {
    /// The single predecessor outside the loop; the pass needs one to evaluate
    /// an address at the loop's entry value.
    pub preheader_idx: usize,
    /// Predecessors inside the loop, which is every back edge.
    pub latch_indices: Vec<usize>,
}
/// The loop's single outside predecessor and its back edges.
///
/// A preheader is inserted when the header has more than one predecessor from
/// outside, since the entry value has to be evaluated somewhere that reaches the
/// header and nothing else.
pub(super) fn header_edges(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
) -> Option<HeaderEdges> {
    let split = |func: &Function| -> (Vec<usize>, Vec<usize>) {
        let preds = predecessor_indices(func);
        preds[loop_info.header_idx]
            .iter()
            .copied()
            .partition(|idx| loop_info.body.contains(idx))
    };

    let (latch_indices, outside) = split(func);
    if latch_indices.is_empty() {
        return None;
    }

    // One outside predecessor whose only successor is the header already is a
    // preheader, whatever built it.
    if outside.len() == 1 {
        let idx = outside[0];
        if let Some(EffectfulOp::Jump { target, args }) = func.blocks[idx].ops.last()
            && *target == func.blocks[loop_info.header_idx].id
            && args.len() == func.blocks[loop_info.header_idx].param_types.len()
        {
            return Some(HeaderEdges {
                preheader_idx: idx,
                latch_indices,
            });
        }
    }

    let preheader_idx = insert_preheader(func, egraph, loop_info);
    if preheader_idx == loop_info.header_idx {
        return None;
    }
    let (latch_indices, _) = split(func);
    Some(HeaderEdges {
        preheader_idx,
        latch_indices,
    })
}
/// The header parameters every back edge passes back as `param + constant`.
pub(super) fn induction_vars(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    block_params: &BTreeMap<(BlockId, u32), ClassId>,
) -> Vec<InductionVar> {
    let header_id = func.blocks[loop_info.header_idx].id;
    let param_count = func.blocks[loop_info.header_idx].param_types.len();
    let preds = predecessor_indices(func);
    let latches: Vec<usize> = preds[loop_info.header_idx]
        .iter()
        .copied()
        .filter(|idx| loop_info.body.contains(idx))
        .collect();
    if latches.is_empty() {
        return vec![];
    }

    let mut ivs = Vec::new();
    for param_idx in 0..param_count {
        let Some(&class) = block_params.get(&(header_id, param_idx as u32)) else {
            continue;
        };
        let class = egraph.unionfind.find_immutable(class);

        let mut step: Option<i64> = None;
        let mut consistent = true;
        for &latch_idx in &latches {
            let Some(arg) = header_arg(func, latch_idx, header_id, param_idx) else {
                consistent = false;
                break;
            };
            match increment_of(egraph, arg, class) {
                Some(c) if step.is_none_or(|s| s == c) => step = Some(c),
                _ => {
                    consistent = false;
                    break;
                }
            }
        }

        if let (true, Some(step)) = (consistent, step) {
            ivs.push(InductionVar { class, step });
        }
    }
    ivs
}
/// The header parameters of `loop_info` that are never negative.
///
/// A counting loop `for (i = c; i < n; i += s)` keeps `i` in `[c, n - 1]` on
/// every iteration, and its increment cannot wrap as long as `n - 1 + s` fits
/// the type: `i < n` already caps `i` below the type's maximum, so with `s = 1`
/// any `n` will do, and a larger step needs a constant `n` to show the room.
/// That is a fact about the loop's edges, not about undefined behaviour: it
/// holds for wrapping arithmetic too, which is the only kind the IR has.
///
/// Known bits cannot find this on its own. `i + 1` may carry into the sign bit
/// for all the bits can say, so the bound the exit test supplies is the whole
/// argument.
///
/// Required, each for the reason given:
/// - the header ends in a branch with exactly one successor inside the loop,
///   so every iteration passes the test before it reaches a back edge;
/// - on that edge the condition reads `i < n` or `i <= n` for a signed
///   comparison, with `i` the header parameter itself;
/// - every back edge passes `i + s` for one constant `s > 0`;
/// - every edge from outside passes a value [`is_nonnegative`] proves.
pub(super) fn nonnegative_induction_vars(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    block_params: &BTreeMap<(BlockId, u32), ClassId>,
) -> Vec<ClassId> {
    let header = &func.blocks[loop_info.header_idx];
    let Some(EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        ..
    }) = header.ops.last()
    else {
        return vec![];
    };
    let idx_of = block_id_to_idx(func);
    let in_loop = |id: &BlockId| idx_of.get(id).is_some_and(|i| loop_info.body.contains(i));
    let body_cc = match (in_loop(bb_true), in_loop(bb_false)) {
        (true, false) => *cc,
        (false, true) => cc.negated(),
        _ => return vec![],
    };
    let cond = egraph.unionfind.find_immutable(cond.class());
    let Some(cmp) = egraph
        .class(cond)
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::Pure(PureOp::Icmp(_))))
    else {
        return vec![];
    };
    let (lhs, rhs) = (
        egraph.unionfind.find_immutable(cmp.children[0]),
        egraph.unionfind.find_immutable(cmp.children[1]),
    );

    let preds = predecessor_indices(func);
    let outside: Vec<usize> = preds[loop_info.header_idx]
        .iter()
        .copied()
        .filter(|idx| !loop_info.body.contains(idx))
        .collect();
    if outside.is_empty() {
        return vec![];
    }

    let mut found = Vec::new();
    for iv in induction_vars(func, egraph, loop_info, block_params) {
        if iv.step <= 0 {
            continue;
        }
        let ty = &egraph.class(iv.class).ty;
        if !ty.is_integer() {
            continue;
        }
        let max = (1i128 << (ty.bit_width() - 1)) - 1;

        let (body_cc, bound) = if lhs == iv.class {
            (body_cc, rhs)
        } else if rhs == iv.class {
            match body_cc.swapped() {
                Some(cc) => (cc, lhs),
                None => continue,
            }
        } else {
            continue;
        };
        let bound_const = egraph.get_constant(bound).map(|(v, _)| v as i128);
        // The largest value the parameter holds on the edge into the body.
        let largest = match (body_cc, bound_const) {
            (CondCode::Slt, Some(n)) => n - 1,
            (CondCode::Slt, None) => max - 1,
            (CondCode::Sle, Some(n)) => n,
            _ => continue,
        };
        if largest + iv.step as i128 > max {
            continue;
        }

        let header_id = header.id;
        let param_idx = (0..header.param_types.len()).find(|&i| {
            block_params
                .get(&(header_id, i as u32))
                .is_some_and(|&c| egraph.unionfind.find_immutable(c) == iv.class)
        });
        let Some(param_idx) = param_idx else {
            continue;
        };
        let enters_nonnegative = outside.iter().all(|&pred| {
            header_arg(func, pred, header_id, param_idx)
                .is_some_and(|arg| is_nonnegative(func, egraph, &preds, arg, &mut BTreeSet::new()))
        });
        if enters_nonnegative {
            found.push(iv.class);
        }
    }
    found
}

/// Whether `c` is never negative, as far as its constant, its known bits and
/// the block parameters it passes through can show.
///
/// A loop's entry value rarely reaches the header as the constant itself: LICM's
/// preheader forwards it through a parameter of its own, and an inner loop's
/// bound or start may be the outer loop's index. So a block parameter is
/// non-negative when everything its predecessors pass is, and a parameter met
/// twice on the way -- a cycle, which only a loop header closes -- is not, since
/// that is the claim being proved rather than evidence for it.
fn is_nonnegative(
    func: &Function,
    egraph: &EGraph,
    preds: &[Vec<usize>],
    c: ClassId,
    visiting: &mut BTreeSet<ClassId>,
) -> bool {
    let c = egraph.unionfind.find_immutable(c);
    let ty = &egraph.class(c).ty;
    if !ty.is_integer() {
        return false;
    }
    let sign_bit = 1u64 << (ty.bit_width() - 1);
    if egraph.get_known_bits(c).known_zeros & sign_bit != 0 {
        return true;
    }
    if let Some((v, _)) = egraph.get_constant(c) {
        return v >= 0;
    }
    let Some(Op::Pure(PureOp::BlockParam(block, idx, _))) = single_node(egraph, c).map(|n| &n.op)
    else {
        return false;
    };
    if !visiting.insert(c) {
        return false;
    }
    let Some(block_idx) = func.blocks.iter().position(|b| b.id == *block) else {
        return false;
    };
    !preds[block_idx].is_empty()
        && preds[block_idx].iter().all(|&pred| {
            header_arg(func, pred, *block, *idx as usize)
                .is_some_and(|arg| is_nonnegative(func, egraph, preds, arg, visiting))
        })
}

/// Record every loop's non-negative header parameters as a known-zero sign bit.
///
/// The e-graph's known-bits facts are where the rules look, and a block
/// parameter is otherwise opaque to them: what turns `sext` of an array index
/// into the zero-extension that costs nothing is this one bit.
pub(super) fn record_nonnegative_indices(func: &Function, egraph: &mut EGraph) {
    let block_params = egraph.block_param_classes();
    // Outermost first, as `detect_loops` returns them, and recorded before the
    // next loop is read: an inner loop that starts at the outer index sees the
    // outer loop's fact.
    for loop_info in detect_loops(func) {
        for class in nonnegative_induction_vars(func, egraph, &loop_info, &block_params) {
            let sign_bit = 1u64 << (egraph.class(class).ty.bit_width() - 1);
            egraph.add_known_bits(
                class,
                KnownBits {
                    known_zeros: sign_bit,
                    known_ones: 0,
                },
            );
            if crate::trace::is_enabled("indvar") {
                eprintln!("[indvar] c{} is never negative", class.0);
            }
        }
    }
}

/// The argument `pred` passes to `header_id` at `param_idx`.
pub(super) fn header_arg(
    func: &Function,
    pred_idx: usize,
    header_id: BlockId,
    param_idx: usize,
) -> Option<ClassId> {
    match func.blocks[pred_idx].ops.last()? {
        EffectfulOp::Jump { target, args } if *target == header_id => {
            args.class_ids().nth(param_idx)
        }
        EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => {
            // Both edges of one branch can target the header; they must agree,
            // and a disagreement is not an induction variable.
            let t = (*bb_true == header_id).then(|| true_args.class_ids().nth(param_idx));
            let f = (*bb_false == header_id).then(|| false_args.class_ids().nth(param_idx));
            match (t, f) {
                (Some(a), None) | (None, Some(a)) => a,
                (Some(a), Some(b)) if a == b => a,
                _ => None,
            }
        }
        _ => None,
    }
}
/// `c` as `base + k`, for a constant `k`.
///
/// A parameter a back edge passes back untouched has step 0, and saying so is
/// what makes a value the loop only *carries* -- a bound, a base, an outer
/// loop's index threaded through an inner header -- readable as invariant.
/// `collect_loop_defined_classes` cannot: every parameter of a loop-body block
/// is defined in the loop by its rule, which is right for the recurrence and
/// wrong for everything riding beside it.
pub(super) fn increment_of(egraph: &EGraph, c: ClassId, base: ClassId) -> Option<i64> {
    if egraph.unionfind.find_immutable(c) == base {
        return Some(0);
    }
    let node = single_node(egraph, c)?;
    if !matches!(node.op, Op::Pure(PureOp::Add)) {
        return None;
    }
    let (x, y) = (
        egraph.unionfind.find_immutable(node.children[0]),
        egraph.unionfind.find_immutable(node.children[1]),
    );
    if x == base {
        egraph.get_constant(y).map(|(v, _)| v)
    } else if y == base {
        egraph.get_constant(x).map(|(v, _)| v)
    } else {
        None
    }
}
/// How much `c` changes per iteration, or `None` when that is not a constant.
///
/// Loop-invariant classes change by 0 and the induction variable by its step;
/// the rest is the arithmetic that distributes over a difference. `sext` passes
/// the step through -- see the module comment for the one input where that is
/// not exact and why an address cannot reach it.
#[allow(clippy::too_many_arguments)]
pub(super) fn affine_step(
    egraph: &EGraph,
    c: ClassId,
    iv: &InductionVar,
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
    step_cache: &mut HashMap<ClassId, Option<i64>>,
    depth: u32,
) -> Option<i64> {
    // A cycle in the e-graph is reachable through a block parameter, and the
    // depth bound is what keeps this from following one.
    if depth > 32 {
        return None;
    }
    let c = egraph.unionfind.find_immutable(c);
    if let Some(&cached) = step_cache.get(&c) {
        return cached;
    }
    if c == iv.class {
        return Some(iv.step);
    }
    // Another parameter of the same header that also moves would make the
    // entry value depend on two recurrences, and only one is substituted.
    if let Some(&step) = param_steps.get(&c) {
        return (step == 0).then_some(0);
    }
    if is_invariant(egraph, c, param_steps, loop_defined, invariant_cache) {
        return Some(0);
    }

    let result = (|| {
        let node = single_node(egraph, c)?;
        let child = |i: usize| egraph.unionfind.find_immutable(node.children[i]);
        let mut recurse = |cid: ClassId, step_cache: &mut HashMap<ClassId, Option<i64>>| {
            affine_step(
                egraph,
                cid,
                iv,
                param_steps,
                loop_defined,
                invariant_cache,
                step_cache,
                depth + 1,
            )
        };
        match node.op {
            Op::Pure(PureOp::Add) => {
                let a = recurse(child(0), step_cache)?;
                let b = recurse(child(1), step_cache)?;
                a.checked_add(b)
            }
            Op::Pure(PureOp::Sub) => {
                let a = recurse(child(0), step_cache)?;
                let b = recurse(child(1), step_cache)?;
                a.checked_sub(b)
            }
            Op::Pure(PureOp::Mul) => {
                // Only a constant multiplier scales a step into another step; a
                // loop-invariant one would make the increment a register.
                let (var, konst) =
                    match (egraph.get_constant(child(0)), egraph.get_constant(child(1))) {
                        (None, Some((k, _))) => (child(0), k),
                        (Some((k, _)), None) => (child(1), k),
                        _ => return None,
                    };
                recurse(var, step_cache)?.checked_mul(konst)
            }
            Op::Pure(PureOp::Shl) => {
                let (k, _) = egraph.get_constant(child(1))?;
                let shift = u32::try_from(k).ok()?;
                recurse(child(0), step_cache)?.checked_shl(shift)
            }
            Op::Pure(PureOp::Sext(_)) => recurse(child(0), step_cache),
            _ => None,
        }
    })();

    step_cache.insert(c, result);
    result
}
/// What each of the header's parameters is on entry to the loop: the class the
/// preheader passes at that position.
///
/// **Every one of them, not just the induction variable.** A header parameter
/// names a value only inside its own block, so an expression rebuilt in the
/// preheader has to say `n` and `i` the way the preheader says them, and an
/// entry value that keeps the header's own parameter classes reads whatever the
/// preheader happens to hold there.
pub(super) fn entry_values(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    edges: &HeaderEdges,
) -> Option<BTreeMap<ClassId, ClassId>> {
    let header_id = func.blocks[loop_info.header_idx].id;
    let block_params = egraph.block_param_classes();
    let args: Vec<ClassId> = match func.blocks[edges.preheader_idx].ops.last()? {
        EffectfulOp::Jump { target, args } if *target == header_id => args.class_ids().collect(),
        _ => return None,
    };

    let mut entry = BTreeMap::new();
    for idx in 0..func.blocks[loop_info.header_idx].param_types.len() {
        let Some(&param) = block_params.get(&(header_id, idx as u32)) else {
            continue;
        };
        let arg = *args.get(idx)?;
        entry.insert(
            egraph.unionfind.find_immutable(param),
            egraph.unionfind.find_immutable(arg),
        );
    }
    Some(entry)
}
/// `c` with every header parameter replaced by its value on entry to the loop.
///
/// Returns `None` for an expression that cannot be rebuilt there, which is any
/// value the loop itself produces: a load result, or a parameter of a block
/// inside the loop other than the header's.
pub(super) fn rebuild_at_entry(
    egraph: &mut EGraph,
    c: ClassId,
    entry: &BTreeMap<ClassId, ClassId>,
    memo: &mut HashMap<ClassId, Option<ClassId>>,
) -> Option<ClassId> {
    let c = egraph.unionfind.find_immutable(c);
    if let Some(&substituted) = entry.get(&c) {
        return Some(substituted);
    }
    if let Some(&cached) = memo.get(&c) {
        return cached;
    }

    let node = single_node(egraph, c)?.clone();
    if matches!(node.op, Op::Pure(PureOp::BlockParam(..))) || is_effect_placeholder(&node.op) {
        memo.insert(c, None);
        return None;
    }
    let mut children = node.children.clone();
    let mut changed = false;
    for child in children.iter_mut() {
        if *child == ClassId::NONE {
            continue;
        }
        let rebuilt = rebuild_at_entry(egraph, *child, entry, memo)?;
        if rebuilt != egraph.unionfind.find_immutable(*child) {
            changed = true;
        }
        *child = rebuilt;
    }

    let result = if changed {
        egraph.add(ENode {
            op: node.op,
            children,
        })
    } else {
        c
    };
    memo.insert(c, Some(result));
    Some(result)
}
/// Whether the loop leaves `c` alone.
///
/// A header parameter every back edge passes back untouched is loop-invariant
/// and [`is_class_loop_invariant`] cannot say so: its rule is that every
/// parameter of a loop-body block is defined in the loop, which is right for
/// the recurrence and wrong for everything riding beside it -- a bound, a base
/// pointer, an outer loop's index threaded through an inner header. `a[i*n+k]`
/// is exactly that case, and taking the delegated answer leaves the pass with
/// nothing to reduce anywhere.
pub(super) fn is_invariant(
    egraph: &EGraph,
    c: ClassId,
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    cache: &mut HashMap<ClassId, bool>,
) -> bool {
    let c = egraph.unionfind.find_immutable(c);
    if let Some(&step) = param_steps.get(&c) {
        return step == 0;
    }
    if let Some(&cached) = cache.get(&c) {
        return cached;
    }
    if loop_defined.contains(&c) {
        cache.insert(c, false);
        return false;
    }
    // A class can reach itself through a parameter; the pessimistic entry is
    // what stops the walk.
    cache.insert(c, false);
    let result = match single_node(egraph, c) {
        Some(node) if !is_effect_placeholder(&node.op) => {
            let children = node.children.clone();
            children.iter().all(|&child| {
                child == ClassId::NONE
                    || is_invariant(egraph, child, param_steps, loop_defined, cache)
            })
        }
        _ => false,
    };
    cache.insert(c, result);
    result
}
/// The pure-op stand-ins for an effectful op's result, which no analysis here
/// may look through.
pub(super) fn is_effect_placeholder(op: &Op) -> bool {
    matches!(
        op,
        Op::Pseudo(PseudoOp::LoadResult(..))
            | Op::Pseudo(PseudoOp::CallResult(..))
            | Op::Pseudo(PseudoOp::StoreBarrier)
            | Op::Pseudo(PseudoOp::VoidCallBarrier)
    )
}
/// The class's node, when it holds exactly one.
///
/// The pass runs before saturation, where a class is one expression. A class
/// holding several is one two passes have already proved equal, and rebuilding
/// it at the loop's entry value would have to pick between them.
pub(super) fn single_node(egraph: &EGraph, c: ClassId) -> Option<&ENode> {
    let class = egraph.class(egraph.unionfind.find_immutable(c));
    match class.nodes.as_slice() {
        [node] => Some(node),
        _ => None,
    }
}
