//! Puts the vector loop a [`Plan`] describes in front of the scalar one.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::compile::dependence::OverlapCheck;
use crate::compile::indvar::{HeaderEdges, entry_values, rebuild_at_entry};
use crate::compile::licm::LoopInfo;
use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use super::group::{Group, store_effects};
use super::ranges::{RangeCheck, unless_ranges_meet};
use super::reduce::{Combine, Reduction, ReductionKind, first_position, horizontal};
use super::repeat::Extreme;
use super::translate::{Placed, Translator};
use super::{Counter, End, Plan, VecBound};

pub(super) const NOT_ENTERED: &str = "the preheader does not jump to the header";

pub(super) fn constant(egraph: &mut EGraph, v: i64, ty: &Type) -> ClassId {
    egraph.add_op(PureOp::Iconst(v, ty.clone()), &[])
}

/// Adds the parameters of block `block`, one per type.
pub(super) fn block_params(egraph: &mut EGraph, block: BlockId, types: &[Type]) -> Vec<ClassId> {
    let params = types.iter().enumerate();
    params
        .map(|(idx, ty)| egraph.add_op(PureOp::BlockParam(block, idx as u32, ty.clone()), &[]))
        .collect()
}

/// Returns, for every value a load group reads, the group and the field.
pub(super) fn loaded_fields(
    egraph: &EGraph,
    groups: &[Group],
) -> BTreeMap<ClassId, (usize, usize)> {
    let loads = groups.iter().enumerate().filter(|(_, g)| !g.is_store);
    loads
        .flat_map(|(k, g)| g.members.iter().map(move |m| (k, m)))
        .map(|(k, m)| (egraph.unionfind.find_immutable(m.value), (k, m.field)))
        .collect()
}

/// Sends the preheader's jump to `from` into `to` instead, which takes the same
/// arguments and then `extra`.
pub(super) fn enter_instead(
    func: &mut Function,
    preheader_idx: usize,
    from: BlockId,
    to: BlockId,
    extra: Vec<ClassId>,
) -> Result<(), String> {
    match func.blocks[preheader_idx].ops.last_mut() {
        Some(EffectfulOp::Jump { target, args }) if *target == from => {
            *target = to;
            let mut entry: Vec<ClassId> = args.class_ids().collect();
            entry.extend(extra);
            *args = TermArgs::Classes(entry);
            Ok(())
        }
        _ => Err(NOT_ENTERED.into()),
    }
}

/// The vector loop [`splice`] made.
pub(super) struct Spliced {
    pub(super) header: BlockId,
    /// Whether it carries an induction vector.
    pub(super) induction: bool,
    pub(super) extremes: Vec<Extreme>,
    /// The values [`Plan::shared`] loads.
    pub(super) shared: Vec<(ClassId, ClassId)>,
    /// The bound of a loop doing [`Plan::in_front`] vectors a round.
    pub(super) wide_bound: Option<ClassId>,
    /// The bound of one doing [`Plan::in_ymm`] vectors a round.
    pub(super) ymm_bound: Option<ClassId>,
}

/// Put a vector loop between the preheader and the header.
///
/// The vector header takes the scalar header's parameters, so its exit can
/// hand every one back, then one accumulator per sum, then the positions of
/// those that keep one, then the induction vector if any expression reads the counter. A loop with sums leaves through
/// [`fold_on_exit`]'s block, which folds each accumulator into its scalar sum
/// once: on the exit edge itself the fold would be computed in the vector
/// header, every iteration.
pub(super) fn splice(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    edges: &HeaderEdges,
    plan: &Plan,
) -> Result<Spliced, String> {
    let Plan {
        counter,
        lanes,
        per_vector,
        groups,
        reductions,
        ..
    } = plan;
    let per_vector = *per_vector;
    let header_id = func.blocks[loop_info.header_idx].id;
    let mut param_types = func.blocks[loop_info.header_idx].param_types.clone();
    let scalar_arity = param_types.len();
    let positions = reductions.iter().filter(|r| r.position.is_some());
    param_types.extend(reductions.iter().chain(positions).map(|_| Type::V128));
    let vec_header_id = func.fresh_block_id();
    let vec_body_id = func.fresh_block_id();
    let mut vec_params = block_params(egraph, vec_header_id, &param_types);

    let vec_i = vec_params[counter.param_idx];
    let mut tr = translator(
        egraph,
        plan,
        header_id,
        (vec_header_id, param_types.len() as u32),
        &vec_params[..scalar_arity],
    );
    let uniform = plan.uniform_loads.iter().map(|(at, load)| (*at, load));
    let uniform = place_uniform_loads(&mut tr, egraph, uniform)?;
    let vec_stores = store_effects(&mut tr, egraph, groups)?;
    let (next_accs, extremes) = next_totals(&mut tr, egraph, plan, &vec_params, scalar_arity)?;
    if tr.widened {
        crate::trace::fired("vec-widened");
    }
    if tr.converted {
        crate::trace::fired("vec-int-to-float");
    }
    if tr.pairs.keys().any(|&c| egraph.class(c).ty == Type::I64) {
        crate::trace::fired("vec-wide-integer");
    }
    let loaded = |group: &usize| Some(egraph.find_immutable(tr.group_fields.get(group)?[0]));
    let pair = |(first, second): &(usize, usize)| loaded(first).zip(loaded(second));
    let shared = plan.shared.iter().filter_map(pair).collect();
    let induction = tr.induction;
    if induction.is_some() && counter.step.abs() != 1 {
        return Err("a value that reads a counter stepping by more than one".into());
    }
    let mut placed = tr.effects;
    placed.extend(vec_stores);
    placed.extend(uniform);
    placed.sort_by_key(|&(key, _)| key);

    let entry_params = entry_values(func, egraph, loop_info, edges).ok_or(NOT_ENTERED)?;
    let entry = Entry {
        params: &entry_params,
        loop_defined: &plan.loop_defined,
    };
    let bound_of = |egraph: &mut EGraph, bound: &VecBound| {
        entry_bound(egraph, counter, bound, &entry, &plan.checks, &plan.ranges)
    };
    let in_front = plan.in_front.as_ref();
    let wide_bound = in_front
        .map(|(_, wide)| bound_of(egraph, wide))
        .transpose()?;
    let ymm_bound = plan
        .in_ymm
        .as_ref()
        .map(|(_, bound)| bound_of(egraph, bound))
        .transpose()?;
    // From the wide bound where that says as much, so that what the checks found does not
    // have to be kept for a second bound while the wide loop runs.
    let past_wide = in_front.and_then(|(_, wide)| counter.bound_past(wide, &plan.vec_bound));
    let bound = match (wide_bound, past_wide) {
        (Some(wide), Some(past)) => {
            let past = constant(egraph, past, &counter.ty);
            egraph.add_op(PureOp::Add, &[wide, past])
        }
        _ => bound_of(egraph, &plan.vec_bound)?,
    };
    // Leaving for the scalar loop when the test does not hold.
    let keep_going = counter.vector_test();
    let cond = egraph.add_op(PureOp::Icmp(keep_going), &[vec_i, bound]);
    let stride = constant(egraph, counter.step * per_vector, &counter.ty);
    let mut back_args = vec_params.clone();
    back_args[counter.param_idx] = egraph.add_op(PureOp::Add, &[vec_i, stride]);
    back_args.splice(scalar_arity.., next_accs);

    let mut preheader_extra = identities(egraph, reductions);
    if let Some(induction) = induction {
        param_types.push(Type::V128);
        preheader_extra.push(induction_start(egraph, counter, *lanes, per_vector));
        let step = lanes.splat_bits(counter.step * per_vector);
        let step = Translator::vec(egraph, VecOp::Const(step), &[]);
        let next = Translator::vec(egraph, VecOp::Add(*lanes), &[induction, step]);
        back_args.push(next);
        vec_params.push(induction);
    }

    // The way out: straight into the scalar loop, or through a block that folds
    // the sums first.
    let entry: Vec<ClassId> = match func.blocks[edges.preheader_idx].ops.last() {
        Some(EffectfulOp::Jump { target, args }) if *target == header_id => {
            args.class_ids().collect()
        }
        _ => return Err(NOT_ENTERED.into()),
    };
    let vec_exit = (!reductions.is_empty()).then(|| {
        let id = func.fresh_block_id();
        fold_on_exit(egraph, plan, id, header_id, &param_types, &entry)
    });
    let (exit_target, exit_args) = match &vec_exit {
        Some(block) => (block.id, vec_params),
        None => {
            vec_params.truncate(scalar_arity);
            (header_id, vec_params)
        }
    };

    let mut vec_header = BasicBlock::new(vec_header_id, param_types);
    vec_header.ops.push(EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc: keep_going,
        bb_true: vec_body_id,
        bb_false: exit_target,
        true_args: TermArgs::Classes(vec![]),
        false_args: TermArgs::Classes(exit_args),
        line: func.blocks[loop_info.header_idx].end_line(),
    });
    let mut vec_body = BasicBlock::new(vec_body_id, vec![]);
    vec_body.ops.extend(placed.into_iter().map(|(_, op)| op));
    vec_body.ops.push(EffectfulOp::Jump {
        target: vec_header_id,
        args: TermArgs::Classes(back_args),
    });
    // The preheader enters the vector loop with the scalar one's values, the
    // accumulators and the induction vector's start.
    enter_instead(
        func,
        edges.preheader_idx,
        header_id,
        vec_header_id,
        preheader_extra,
    )?;
    func.blocks.push(vec_header);
    func.blocks.push(vec_body);
    func.blocks.extend(vec_exit);
    Ok(Spliced {
        header: vec_header_id,
        induction: induction.is_some(),
        extremes,
        shared,
        wide_bound,
        ymm_bound,
    })
}

/// Returns what says the loop's values over lanes, from the vector header's parameters in
/// place of the scalar header `header`'s. `induction_param` is the one an induction vector
/// would be.
fn translator<'a>(
    egraph: &mut EGraph,
    plan: &'a Plan,
    header: BlockId,
    induction_param: (BlockId, u32),
    vec_params: &[ClassId],
) -> Translator<'a> {
    let counter = &plan.counter;
    // A vector covers `L` elements from the lowest, and an address is the
    // lowest one's: the counter itself counting up, `L - 1` below it counting
    // down.
    let vec_i = vec_params[counter.param_idx];
    let lowest = if counter.step > 0 {
        vec_i
    } else {
        let back = constant(egraph, -(plan.per_vector - 1), &counter.ty);
        egraph.add_op(PureOp::Add, &[vec_i, back])
    };
    let substitution: BTreeMap<ClassId, ClassId> = (0..vec_params.len())
        .filter_map(|idx| {
            let vec = if idx == counter.param_idx {
                lowest
            } else {
                vec_params[idx]
            };
            let scalar = egraph.block_param_class(header, idx as u32)?;
            Some((scalar, vec))
        })
        .collect();
    Translator {
        lanes: plan.lanes,
        counter: counter.class,
        induction_param,
        induction: None,
        substitution,
        uniform: BTreeSet::new(),
        joins: &plan.joins,
        groups: &plan.groups,
        loads: loaded_fields(egraph, &plan.groups),
        group_fields: HashMap::new(),
        param_steps: &plan.param_steps,
        loop_defined: &plan.loop_defined,
        invariant_cache: HashMap::new(),
        rebuild_memo: HashMap::new(),
        memo: HashMap::new(),
        wide_memo: HashMap::new(),
        pairs: HashMap::new(),
        widened: false,
        converted: false,
        effects: Vec::new(),
    }
}

/// Rebuilds the loads every lane makes from one address, each a scalar load in
/// its own place, and tells `tr` their results. `loads` gives each with its place, in
/// body order, since a later one's address may read an earlier one.
pub(super) fn place_uniform_loads<'a>(
    tr: &mut Translator,
    egraph: &mut EGraph,
    loads: impl Iterator<Item = (usize, &'a EffectfulOp)>,
) -> Result<Vec<Placed>, String> {
    let mut placed = Vec::new();
    for (position, load) in loads {
        let EffectfulOp::Load {
            addr, ty, result, ..
        } = load
        else {
            unreachable!("a uniform load is a load");
        };
        let addr = tr
            .scalar(egraph, addr.class())
            .ok_or("a uniform address not in the vector loop's terms")?;
        let uid = egraph.fresh_effect_uid();
        let new = egraph.add_op(PseudoOp::LoadResult(uid, ty.clone()), &[]);
        let old = egraph.unionfind.find_immutable(result.class());
        tr.substitution.insert(old, new);
        tr.uniform.insert(old);
        let load = EffectfulOp::Load {
            addr: EffOperand::Class(addr),
            ty: ty.clone(),
            result: EffOperand::Class(new),
            within: None,
            line: load.line(),
        };
        placed.push(((position, 0), load));
    }
    Ok(placed)
}

/// The value every accumulator starts at, which is its operation's identity in each lane.
/// Behind them the positions, which say nothing before a value better than that is found.
fn identities(egraph: &mut EGraph, reductions: &[Reduction]) -> Vec<ClassId> {
    let start = |r: &Reduction| {
        let lanes = r.acc_lanes();
        let identity = r.combine.identity(&lanes.lane_type());
        Translator::vec(egraph, VecOp::Const(lanes.splat_bits(identity)), &[])
    };
    let mut all: Vec<ClassId> = reductions.iter().map(start).collect();
    for _ in reductions.iter().filter(|r| r.position.is_some()) {
        all.push(Translator::vec(egraph, VecOp::Const(0), &[]));
    }
    all
}

/// Returns the accumulators after one vector, and those that hold a largest or smallest.
/// They are the vector header's parameters `params` from `first` on, and the positions the
/// ones after.
fn next_totals(
    tr: &mut Translator,
    egraph: &mut EGraph,
    plan: &Plan,
    params: &[ClassId],
    first: usize,
) -> Result<(Vec<ClassId>, Vec<Extreme>), String> {
    let reductions = &plan.reductions;
    let mut next = Vec::new();
    let mut next_positions = Vec::new();
    let mut extremes = Vec::new();
    for (r, param) in reductions.iter().zip(first..) {
        let (combine, lanes) = (r.combine, r.acc_lanes());
        let addend = vector_addend(tr, egraph, r)?;
        if !matches!(combine, Combine::Pick(_)) {
            next.push(combine.in_lanes(egraph, lanes, params[param], addend));
            continue;
        }
        let position = match r.position {
            Some(_) => {
                let at = tr.of(egraph, plan.counter.class);
                let param = first + reductions.len() + next_positions.len();
                Some((param, at.ok_or("a position not in lanes")?))
            }
            None => None,
        };
        let extreme = Extreme {
            param,
            combine,
            lanes,
            addend,
            position,
        };
        let so_far = (params[param], position.map(|(param, _)| params[param]));
        let (value, at) = extreme.better(egraph, so_far, (addend, position.map(|(_, at)| at)));
        next.push(value);
        next_positions.extend(at);
        extremes.push(extreme);
    }
    next.extend(next_positions);
    Ok((next, extremes))
}

/// Returns what one vector combines into the lanes of `r`'s accumulator: its addend lane
/// by lane, or summed into wider lanes first.
fn vector_addend(
    tr: &mut Translator,
    egraph: &mut EGraph,
    r: &Reduction,
) -> Result<ClassId, String> {
    let acc_lanes = r.acc_lanes();
    let mut addend = None;
    for t in &r.terms {
        let v = tr
            .of(egraph, t.class)
            .ok_or("a reduced value that is not lane-wise")?;
        addend = Some(match (addend, t.negated) {
            (None, false) => v,
            (None, true) => {
                let zero = Translator::vec(egraph, VecOp::Const(0), &[]);
                Translator::vec(egraph, VecOp::Sub(acc_lanes), &[zero, v])
            }
            (Some(a), false) => r.combine.in_lanes(egraph, acc_lanes, a, v),
            (Some(a), true) => Translator::vec(egraph, VecOp::Sub(acc_lanes), &[a, v]),
        });
    }
    let addend = addend.expect("a step combines at least one term");
    Ok(match r.kind {
        ReductionKind::Lanes(_) => addend,
        ReductionKind::Bytes => Translator::vec(egraph, VecOp::SumBytes, &[addend]),
        ReductionKind::Words => Translator::vec(egraph, VecOp::SumWordPairs, &[addend]),
    })
}

/// Where a loop is entered, and what its values are there.
pub(super) struct Entry<'a> {
    /// Each header parameter's value.
    pub(super) params: &'a BTreeMap<ClassId, ClassId>,
    pub(super) loop_defined: &'a BTreeSet<ClassId>,
}

impl Entry<'_> {
    /// Returns `value` computed on entry, with `set` in place of the loop's own
    /// values.
    pub(super) fn value_with(
        &self,
        egraph: &mut EGraph,
        value: ClassId,
        set: &[(ClassId, ClassId)],
    ) -> Result<ClassId, String> {
        let mut params = self.params.clone();
        params.extend(set.iter().copied());
        rebuild_at_entry(
            egraph,
            value,
            &params,
            self.loop_defined,
            &mut HashMap::new(),
        )
        .ok_or_else(|| "a value not computable on entry to the loop".into())
    }

    /// Returns one end of a counter of type `ty`, computed on entry.
    pub(super) fn end(&self, egraph: &mut EGraph, end: End, ty: &Type) -> Result<ClassId, String> {
        match end {
            End::Const(k) => Ok(constant(egraph, k, ty)),
            End::Value(value) => self.value_with(egraph, value, &[]),
        }
    }
}

/// Returns the limit the vector loop tests its counter against, computed where
/// the loop is entered: `vec_bound`, or one the test fails from the start where a
/// check finds that the loop's accesses may meet.
pub(super) fn entry_bound(
    egraph: &mut EGraph,
    counter: &Counter,
    vec_bound: &VecBound,
    entry: &Entry,
    checks: &[OverlapCheck],
    ranges: &[RangeCheck],
) -> Result<ClassId, String> {
    let on_entry = |egraph: &mut EGraph, value| entry.value_with(egraph, value, &[]);
    let end = |egraph: &mut EGraph, end| entry.end(egraph, end, &counter.ty);
    let mut bound = match *vec_bound {
        VecBound::Const(k) => constant(egraph, k, &counter.ty),
        VecBound::Below {
            limit,
            floor,
            reach,
        } => {
            let limit = on_entry(egraph, limit)?;
            let floor = constant(egraph, floor, &counter.ty);
            let less = counter.vector_test();
            let below = egraph.add_op(PureOp::Icmp(less), &[limit, floor]);
            let raised = egraph.add_op(PureOp::Select(less), &[below, floor, limit]);
            let back = constant(egraph, -reach, &counter.ty);
            egraph.add_op(PureOp::Add, &[raised, back])
        }
        VecBound::WholeVectors { per_vector } => {
            let init = end(egraph, counter.init)?;
            let limit = end(egraph, counter.limit)?;
            let whole = constant(egraph, -per_vector, &counter.ty);
            let (from, to, onward) = if counter.step > 0 {
                (init, limit, PureOp::Add)
            } else {
                (limit, init, PureOp::Sub)
            };
            let count = egraph.add_op(PureOp::Sub, &[to, from]);
            let covered = egraph.add_op(PureOp::And, &[count, whole]);
            egraph.add_op(onward, &[init, covered])
        }
    };
    if !checks.is_empty() || !ranges.is_empty() {
        let never = end(egraph, counter.never())?;
        for check in checks {
            let first = on_entry(egraph, check.first)?;
            let second = on_entry(egraph, check.second)?;
            bound = unless_overlapping(egraph, check, first, second, never, bound);
        }
        for check in ranges {
            bound = unless_ranges_meet(egraph, check, entry, never, bound)?;
        }
    }
    Ok(bound)
}

/// Returns the induction vector the loop is entered with, the first vector's
/// elements in lane order: `{init, ..., init+L-1}` counting up,
/// `{init-L+1, ..., init}` counting down.
pub(super) fn induction_start(
    egraph: &mut EGraph,
    counter: &Counter,
    lanes: Lanes,
    per_vector: i64,
) -> ClassId {
    // The lowest lane's distance from the counter.
    let first = if counter.step > 0 { 0 } else { 1 - per_vector };
    let from = |start: i64| {
        let bits = lanes_add(lanes, lanes.splat_bits(start), lanes.iota_bits());
        VecOp::Const(bits)
    };
    match counter.init {
        End::Const(init) => Translator::vec(egraph, from(init.wrapping_add(first)), &[]),
        End::Value(init) => {
            let splat = Translator::vec(egraph, VecOp::Splat(lanes), &[init]);
            let offsets = Translator::vec(egraph, from(first), &[]);
            Translator::vec(egraph, VecOp::Add(lanes), &[splat, offsets])
        }
    }
}

/// Builds the block `id` between the vector loop and the scalar header, which
/// folds each accumulator into its scalar total. `types` are the vector
/// header's parameters and `entry` what the scalar loop was entered with.
fn fold_on_exit(
    egraph: &mut EGraph,
    plan: &Plan,
    id: BlockId,
    scalar_header: BlockId,
    types: &[Type],
    entry: &[ClassId],
) -> BasicBlock {
    let counter = &plan.counter;
    let params = block_params(egraph, id, types);
    let (scalars, accumulators) = params.split_at(entry.len());
    let (accumulators, mut positions) = accumulators.split_at(plan.reductions.len());
    let mut to_scalar = scalars.to_vec();
    for (r, &acc) in plan.reductions.iter().zip(accumulators) {
        let total = horizontal(egraph, r.combine, r.acc_lanes(), acc);
        let total = if egraph.class(total).ty == r.ty {
            total
        } else {
            egraph.add_op(PureOp::Trunc(r.ty.clone()), &[total])
        };
        if let (Some(param), Combine::Pick(cc)) = (r.position, r.combine) {
            let (&at, rest) = positions.split_first().expect("a position each");
            positions = rest;
            let start = entry[counter.param_idx];
            let place = first_position(egraph, r, (acc, at), start, counter.step < 0);
            let better = egraph.add_op(PureOp::Icmp(cc), &[total, scalars[r.param_idx]]);
            for (param, found) in [(r.param_idx, total), (param, place)] {
                let arms = [better, found, scalars[param]];
                to_scalar[param] = egraph.add_op(PureOp::Select(cc), &arms);
            }
            continue;
        }
        let combined = r.combine.in_scalars(egraph, scalars[r.param_idx], total);
        let Some(mask) = r.mask else {
            to_scalar[r.param_idx] = combined;
            continue;
        };
        let masked = egraph.add_op(PureOp::And, &[combined, mask]);
        // The mask is a step's, and a loop that may run none leaves a start
        // the mask would change as it was. One of constant length runs some,
        // here or in the scalar loop when an overlap check fails.
        let bits = |c| egraph.get_constant(c).map(|(k, _)| k);
        let fits = match (bits(entry[r.param_idx]), bits(mask)) {
            (Some(start), Some(mask)) => start & mask == start,
            _ => false,
        };
        to_scalar[r.param_idx] = if counter.range().is_some() || fits {
            masked
        } else {
            let ends = [scalars[counter.param_idx], entry[counter.param_idx]];
            let ran = egraph.add_op(PureOp::Icmp(CondCode::Ne), &ends);
            let arms = [ran, masked, scalars[r.param_idx]];
            egraph.add_op(PureOp::Select(CondCode::Ne), &arms)
        };
    }
    let mut block = BasicBlock::new(id, types.to_vec());
    block.ops.push(EffectfulOp::Jump {
        target: scalar_header,
        args: TermArgs::Classes(to_scalar),
    });
    block
}

/// `never` where `first - second` is in the check's range, and `bound` where it is
/// not. A value in place of a branch: the vector loop's own first test fails on
/// `never`, and control is already in the untouched scalar loop.
fn unless_overlapping(
    egraph: &mut EGraph,
    check: &OverlapCheck,
    first: ClassId,
    second: ClassId,
    never: ClassId,
    bound: ClassId,
) -> ClassId {
    let distance = egraph.add_op(PureOp::Sub, &[first, second]);
    let below = constant(egraph, -check.low, &Type::I64);
    let from_low = egraph.add_op(PureOp::Add, &[distance, below]);
    let length = constant(egraph, check.high - check.low + 1, &Type::I64);
    let inside = egraph.add_op(PureOp::Icmp(CondCode::Ult), &[from_low, length]);
    egraph.add_op(PureOp::Select(CondCode::Ult), &[inside, never, bound])
}

/// Two constant vectors added lane by lane, wrapping in each lane.
pub(super) fn lanes_add(lanes: Lanes, a: u128, b: u128) -> u128 {
    let bits = lanes.lane_bits();
    let mask = (1u128 << bits) - 1;
    (0..lanes.count()).fold(0, |acc, i| {
        let shift = i * bits;
        let lane = (((a >> shift) & mask) + ((b >> shift) & mask)) & mask;
        acc | (lane << shift)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_add_wraps_each_lane_alone() {
        // 0xFF + 1 in a byte lane is 0 and carries nothing into the next lane.
        assert_eq!(lanes_add(Lanes::I8x16, 0xFF, 1), 0);
        let start = lanes_add(
            Lanes::I32x4,
            Lanes::I32x4.splat_bits(5),
            Lanes::I32x4.iota_bits(),
        );
        assert_eq!(start, 0x0000_0008_0000_0007_0000_0006_0000_0005);
        // Two negative top lanes: the carry out of the vector is dropped too.
        let minus_one = Lanes::I64x2.splat_bits(-1);
        assert_eq!(
            lanes_add(Lanes::I64x2, minus_one, minus_one),
            Lanes::I64x2.splat_bits(-2)
        );
    }
}
