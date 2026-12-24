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

use crate::egraph::known_bits::{bound_over, type_mask};
use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};

use super::cfg::{BlockList, predecessor_indices};
use super::licm::{LoopInfo, detect_loops, insert_preheader};

/// A header parameter the loop advances by a constant.
pub(super) struct InductionVar {
    /// The `BlockParam` class, canonical.
    pub class: ClassId,
    /// Which parameter of the header it is.
    pub param_idx: usize,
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
    let latch_indices = loop_info.latches.clone();
    let outside = &loop_info.entries;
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

    // The preheader takes over the entries and leaves the back edges alone.
    let preheader_idx = insert_preheader(func, egraph, loop_info);
    if preheader_idx == loop_info.header_idx {
        return None;
    }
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
) -> Vec<InductionVar> {
    let header_id = func.blocks[loop_info.header_idx].id;
    let param_count = func.blocks[loop_info.header_idx].param_types.len();
    let latches = &loop_info.latches;
    if latches.is_empty() {
        return vec![];
    }

    let mut ivs = Vec::new();
    for param_idx in 0..param_count {
        let Some(class) = egraph.block_param_class(header_id, param_idx as u32) else {
            continue;
        };

        let mut step: Option<i64> = None;
        let mut consistent = true;
        for &latch_idx in latches {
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
            ivs.push(InductionVar {
                class,
                param_idx,
                step,
            });
        }
    }
    ivs
}
/// The header parameters of `loop_info` that are never negative, each with the
/// largest value it holds.
///
/// A counting loop `for (i = c; i < n; i += s)` keeps `i` in `[c, n - 1]` in its
/// body, and its increment cannot wrap as long as `n - 1 + s` fits the type:
/// `i < n` already caps `i` below the type's maximum, so with `s = 1` any `n`
/// will do, and a larger step needs a constant `n` to show the room. The header
/// itself also sees the value the test fails on, so the parameter's largest is
/// `n - 1 + s`, or its entry value where that is larger and the body never runs.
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
/// - every edge from outside passes a value [`largest_value`] shows is not negative.
///
/// `preds` gives [`predecessor_indices`] of `func`. It is only called to follow a block
/// parameter, which most entry values are not, so a caller asking about one loop can
/// leave the whole-function list unbuilt until then.
pub(super) fn bounded_induction_vars<'p>(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    preds: &dyn Fn() -> &'p [BlockList],
) -> Vec<(ClassId, u64)> {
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
    let in_loop = |id: &BlockId| loop_info.body.iter().any(|&i| func.blocks[i].id == *id);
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

    let outside = &loop_info.entries;
    if outside.is_empty() {
        return vec![];
    }

    let mut found = Vec::new();
    for iv in induction_vars(func, egraph, loop_info) {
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
        let last = largest + iv.step as i128;
        if last > max {
            continue;
        }

        let entry = outside
            .iter()
            .map(|&pred| {
                let arg = header_arg(func, pred, header.id, iv.param_idx)?;
                largest_value(func, egraph, preds, arg, &mut BTreeMap::new())
            })
            .try_fold(0, |most: u64, value| Some(most.max(value?)));
        if let Some(entry) = entry.filter(|&v| i128::from(v) <= max) {
            found.push((iv.class, entry.max(last.max(0) as u64)));
        }
    }
    found
}

/// The largest value `c` can hold, read as unsigned, as far as the arithmetic
/// that makes it and the block parameters it passes through can show.
///
/// The e-graph records bounds only as the rules run, so before them this works
/// them out from the operands. A loop's entry value also rarely reaches the header
/// as the constant itself: LICM's preheader forwards it through a parameter of its
/// own, and an inner loop's bound or start may be the outer loop's index. So a
/// block parameter is bounded by the largest its predecessors pass.
///
/// `known` holds every answer so far, and `None` for a value still being worked
/// out. Meeting one of those is a cycle, which only a loop header closes, and it
/// has no bound: that is the claim being proved rather than evidence for it.
pub(super) fn largest_value<'p>(
    func: &Function,
    egraph: &EGraph,
    preds: &dyn Fn() -> &'p [BlockList],
    c: ClassId,
    known: &mut BTreeMap<ClassId, Option<u64>>,
) -> Option<u64> {
    let c = egraph.unionfind.find_immutable(c);
    if let Some(&answer) = known.get(&c) {
        return answer;
    }
    let ty = &egraph.class(c).ty;
    if !ty.is_integer() {
        return None;
    }
    let own = egraph.upper_bound(c);
    if own < type_mask(ty) {
        return Some(own);
    }
    known.insert(c, None);
    let node = single_node(egraph, c)?;
    let answer = if let Op::Pure(PureOp::BlockParam(block, idx, _)) = &node.op {
        let block_idx = func.blocks.iter().position(|b| b.id == *block)?;
        let from = &preds()[block_idx];
        if from.is_empty() {
            return None;
        }
        from.iter().try_fold(0, |most: u64, &pred| {
            let arg = header_arg(func, pred, *block, *idx as usize)?;
            Some(most.max(largest_value(func, egraph, preds, arg, known)?))
        })
    } else {
        bound_over(egraph, &node.op, &node.children, ty, |child| {
            let whole = type_mask(&egraph.class(egraph.unionfind.find_immutable(child)).ty);
            largest_value(func, egraph, preds, child, known).unwrap_or(whole)
        })
        .filter(|&most| most < type_mask(ty))
    };
    known.insert(c, answer);
    answer
}

/// Record the range of every loop's counters as an upper bound on their class.
///
/// The e-graph's facts are where the rules look, and a block parameter is
/// otherwise opaque to them: what turns `sext` of an array index into the
/// zero-extension that costs nothing is the sign bit this shows is zero.
pub(super) fn record_counter_ranges(func: &Function, egraph: &mut EGraph) {
    // Outermost first, as `detect_loops` returns them, and recorded before the
    // next loop is read: an inner loop that starts at the outer index sees the
    // outer loop's fact.
    let preds = predecessor_indices(func);
    for loop_info in detect_loops(func) {
        for (class, largest) in bounded_induction_vars(func, egraph, &loop_info, &|| &preds[..]) {
            egraph.add_upper_bound(class, largest);
            crate::trace::fired("counter-range");
            if crate::trace::enabled_for("indvar", &func.name) {
                eprintln!("[indvar] c{} is in 0..={largest}", class.0);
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
/// `c` as `base + k` (or `base - k`), for a constant `k`, which may be added in
/// several parts: a body holding four copies of a round ends in
/// `(((i + 4) + 4) + 4) + 4`.
///
/// A parameter a back edge passes back untouched has step 0, and saying so is
/// what makes a value the loop only *carries* -- a bound, a base, an outer
/// loop's index threaded through an inner header -- readable as invariant.
/// `collect_loop_defined_classes` cannot: every parameter of a loop-body block
/// is defined in the loop by its rule, which is right for the recurrence and
/// wrong for everything riding beside it.
pub(super) fn increment_of(egraph: &EGraph, c: ClassId, base: ClassId) -> Option<i64> {
    let k = |c: ClassId| egraph.get_constant(c).map(|(v, _)| v);
    let mut c = egraph.unionfind.find_immutable(c);
    let mut total = 0i64;
    // Each round of the search takes off one addition, and `MAX_PARTS` ends it on a class
    // that holds a sum of itself.
    for _ in 0..=MAX_PARTS {
        if c == base {
            let bits = egraph.class(c).ty.bit_width();
            let fits = bits >= 64 || (total << (64 - bits)) >> (64 - bits) == total;
            return fits.then_some(total);
        }
        let node = single_node(egraph, c)?;
        let &[x, y] = node.children.as_slice() else {
            return None;
        };
        let (rest, part) = match node.op {
            Op::Pure(PureOp::Add) => match k(y) {
                Some(part) => (x, part),
                None => (y, k(x)?),
            },
            // `i - 1`, which is how a loop counting down is written.
            Op::Pure(PureOp::Sub) => (x, k(y)?.checked_neg()?),
            _ => return None,
        };
        total = total.checked_add(part)?;
        c = egraph.unionfind.find_immutable(rest);
    }
    None
}

/// The most constants [`increment_of`] adds up.
const MAX_PARTS: usize = 32;

/// A linear combination of leaf classes plus a constant: `stack + i*4 - 4` is
/// `{stack: 1, i: 4}` and `-4`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Linear {
    pub terms: BTreeMap<ClassId, i64>,
    pub constant: i64,
}

impl Linear {
    fn constant(k: i64) -> Self {
        Linear {
            terms: BTreeMap::new(),
            constant: k,
        }
    }

    pub(super) fn leaf(c: ClassId) -> Self {
        Linear {
            terms: BTreeMap::from([(c, 1)]),
            constant: 0,
        }
    }

    pub(super) fn coefficient(&self, c: ClassId) -> i64 {
        self.terms.get(&c).copied().unwrap_or(0)
    }

    pub(super) fn minus(&self, other: &Linear) -> Option<Self> {
        self.clone().plus(other, -1)
    }

    fn plus(mut self, other: &Linear, sign: i64) -> Option<Self> {
        for (&leaf, &k) in &other.terms {
            let sum = self.coefficient(leaf).checked_add(k.checked_mul(sign)?)?;
            if sum == 0 {
                self.terms.remove(&leaf);
            } else {
                self.terms.insert(leaf, sum);
            }
        }
        self.constant = self
            .constant
            .checked_add(other.constant.checked_mul(sign)?)?;
        Some(self)
    }

    fn times(mut self, k: i64) -> Option<Self> {
        if k == 0 {
            return Some(Linear::constant(0));
        }
        for v in self.terms.values_mut() {
            *v = v.checked_mul(k)?;
        }
        self.constant = self.constant.checked_mul(k)?;
        Some(self)
    }
}

/// `c` as a [`Linear`] over the classes `leaf` gives a form of their
/// own, or `None` when some part of it is neither linear nor one of those.
///
/// The one analysis of address arithmetic the loop passes share: `add`, `sub`,
/// a `mul` or `shl` by a constant, and `sext` are followed, and anything else
/// must be a leaf. Structure is followed before a class is offered as a leaf,
/// so `stack + 8 + i*4` and `stack + (i + 2)*4` come out as the same terms with
/// their constants summed, and two addresses differing by a constant differ
/// only in [`Linear::constant`].
///
/// The sign extension is read as exact. `sext(i - 1)` and `sext(i) - 1` part
/// company only at `i32::MIN`, and on an address that is an access outside the
/// object being indexed -- the assumption `compile::lsr` documents.
pub(super) fn linear_form(
    egraph: &EGraph,
    c: ClassId,
    leaf: &mut dyn FnMut(ClassId) -> Option<Linear>,
) -> Option<Linear> {
    fn walk(
        egraph: &EGraph,
        c: ClassId,
        leaf: &mut dyn FnMut(ClassId) -> Option<Linear>,
        memo: &mut HashMap<ClassId, Option<Linear>>,
        depth: u32,
    ) -> Option<Linear> {
        // A cycle in the e-graph runs through a block parameter, which has no
        // structure to follow; the bound is for a graph deeper than any
        // address.
        if depth > 32 {
            return None;
        }
        let c = egraph.unionfind.find_immutable(c);
        if let Some(done) = memo.get(&c) {
            return done.clone();
        }
        let result = if let Some((k, _)) = egraph.get_constant(c) {
            Some(Linear::constant(k))
        } else {
            let structural = single_node(egraph, c).and_then(|node| {
                let mut form = |i: usize| walk(egraph, node.children[i], leaf, memo, depth + 1);
                match node.op {
                    Op::Pure(PureOp::Add) => form(0)?.plus(&form(1)?, 1),
                    Op::Pure(PureOp::Sub) => form(0)?.plus(&form(1)?, -1),
                    Op::Pure(PureOp::Mul) => {
                        let k0 = egraph.get_constant(node.children[0]);
                        let k1 = egraph.get_constant(node.children[1]);
                        match (k0, k1) {
                            (None, Some((k, _))) => form(0)?.times(k),
                            (Some((k, _)), None) => form(1)?.times(k),
                            _ => None,
                        }
                    }
                    Op::Pure(PureOp::Shl) => {
                        let (k, _) = egraph.get_constant(node.children[1])?;
                        form(0)?.times(1i64.checked_shl(u32::try_from(k).ok()?)?)
                    }
                    Op::Pure(PureOp::Sext(_)) => form(0),
                    _ => None,
                }
            });
            structural.or_else(|| leaf(c))
        };
        memo.insert(c, result.clone());
        result
    }
    walk(egraph, c, leaf, &mut HashMap::new(), 0)
}

/// The leaves a loop's addresses are linear over: the counter `iv`, and every
/// loop-invariant class. Another parameter that steps is neither, so an
/// address that names it has no form.
pub(super) fn loop_linear_form(
    egraph: &EGraph,
    c: ClassId,
    iv: &InductionVar,
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
) -> Option<Linear> {
    linear_form(egraph, c, &mut |leaf| {
        let known = leaf == iv.class
            || is_invariant(egraph, leaf, param_steps, loop_defined, invariant_cache);
        known.then(|| Linear::leaf(leaf))
    })
}

/// Append `arg` to whichever of `pred`'s successor argument lists targets
/// `header_id`.
pub(super) fn push_header_arg(
    func: &mut Function,
    pred_idx: usize,
    header_id: BlockId,
    arg: ClassId,
) {
    let Some(term) = func.blocks[pred_idx].ops.last_mut() else {
        return;
    };
    match term {
        EffectfulOp::Jump { target, args } if *target == header_id => {
            args.expect_classes_mut().push(arg);
        }
        EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => {
            if *bb_true == header_id {
                true_args.expect_classes_mut().push(arg);
            }
            if *bb_false == header_id {
                false_args.expect_classes_mut().push(arg);
            }
        }
        _ => {}
    }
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
    let args: Vec<ClassId> = match func.blocks[edges.preheader_idx].ops.last()? {
        EffectfulOp::Jump { target, args } if *target == header_id => args.class_ids().collect(),
        _ => return None,
    };

    let mut entry = BTreeMap::new();
    for idx in 0..func.blocks[loop_info.header_idx].param_types.len() {
        let Some(param) = egraph.block_param_class(header_id, idx as u32) else {
            continue;
        };
        let arg = *args.get(idx)?;
        entry.insert(param, egraph.unionfind.find_immutable(arg));
    }
    Some(entry)
}
/// `c` with every header parameter replaced by its value on entry to the loop.
///
/// Returns `None` for an expression that cannot be rebuilt there, which is any
/// value the loop itself produces (`loop_defined`) other than the header's
/// parameters: a load result, or a parameter of a block inside the loop. A
/// block parameter or effect result from outside the loop is kept as it is: it
/// is defined before the loop is entered, so its definition dominates the
/// preheader. An outer loop's index in `a[i*32 + j]` is that case.
pub(super) fn rebuild_at_entry(
    egraph: &mut EGraph,
    c: ClassId,
    entry: &BTreeMap<ClassId, ClassId>,
    loop_defined: &BTreeSet<ClassId>,
    memo: &mut HashMap<ClassId, Option<ClassId>>,
) -> Option<ClassId> {
    let c = egraph.unionfind.find_immutable(c);
    if let Some(&substituted) = entry.get(&c) {
        return Some(substituted);
    }
    if let Some(&cached) = memo.get(&c) {
        return cached;
    }

    if !loop_defined.contains(&c)
        && egraph
            .class(c)
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Pure(PureOp::BlockParam(..))) || n.op.is_barrier())
    {
        return Some(c);
    }
    let node = single_node(egraph, c)?.clone();
    if matches!(node.op, Op::Pure(PureOp::BlockParam(..))) || node.op.is_barrier() {
        memo.insert(c, None);
        return None;
    }
    let mut children = node.children.clone();
    let mut changed = false;
    for child in children.iter_mut() {
        if *child == ClassId::NONE {
            continue;
        }
        let rebuilt = rebuild_at_entry(egraph, *child, entry, loop_defined, memo)?;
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
        // A load or a call the loop does not make was made before it.
        Some(node)
            if matches!(
                node.op,
                Op::Pseudo(
                    PseudoOp::LoadResult(..)
                        | PseudoOp::CallResult(..)
                        | PseudoOp::SecondResult(..)
                )
            ) =>
        {
            true
        }
        Some(node) if !node.op.is_barrier() => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;

    #[test]
    fn a_step_may_be_added_in_parts() {
        let mut g = EGraph::new();
        let i = g.add_op(PureOp::Param(0, Type::I32), &[]);
        let other = g.add_op(PureOp::Param(1, Type::I32), &[]);
        let k = |g: &mut EGraph, v| g.add_op(PureOp::Iconst(v, Type::I32), &[]);
        let (four, one, half) = (k(&mut g, 4), k(&mut g, 1), k(&mut g, 1 << 30));
        assert_eq!(increment_of(&g, i, i), Some(0));

        let mut sum = i;
        for parts in 1..=4 {
            sum = g.add_op(PureOp::Add, &[sum, four]);
            assert_eq!(increment_of(&g, sum, i), Some(4 * parts));
        }
        let less = g.add_op(PureOp::Sub, &[sum, one]);
        assert_eq!(increment_of(&g, less, i), Some(15));
        assert_eq!(increment_of(&g, less, other), None);

        // Together the parts wrap, so no step of the type says what they do.
        let once = g.add_op(PureOp::Add, &[i, half]);
        let twice = g.add_op(PureOp::Add, &[once, half]);
        assert_eq!(increment_of(&g, once, i), Some(1 << 30));
        assert_eq!(increment_of(&g, twice, i), None);
    }
}
