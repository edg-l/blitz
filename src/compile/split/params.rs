//! Block parameters that have to live in a frame slot.
//!
//! A parameter is written by its predecessors' phi copies. Relieving one therefore
//! changes every predecessor, which a reload in its own block cannot express, and
//! the parameters are settled before `victims` looks at anything.
//!
//! A routed parameter gets one slot. Each predecessor stores its argument there
//! (`compile::allocate`), each use reloads it, and `plan::apply_plan_to` starts its
//! range past the block's entry so that it is given no register.

use std::collections::{BTreeMap, BTreeSet};

use crate::compile::barrier::{
    terminator_arg_classes, terminator_arg_destinations, terminator_arg_operands,
};
use crate::compile::cfg::resolve_block_param_vreg;
use crate::egraph::extract::VReg;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::regalloc::VRegBitSet;
use crate::regalloc::interference::clobbered_registers;
use crate::trace;
use crate::x86::reg::{Reg, RegClass};

use super::liveness::{in_slots, live_before, pressures_only};
use super::plan::{PlanBuilder, SlotSpilledParamInfo};
use super::{ClassBudget, Round, SplitRequest};

/// Plans a slot for every XMM parameter no register can hold across a call.
pub(super) fn route_xmm_live_at_calls(round: &Round, plan: &mut PlanBuilder) {
    let mut router = ParamRouter::new(round, plan);
    router.route_xmm_live_at_calls();
    router.commit(plan);
}

/// Plans a slot for every parameter that cannot keep a register where more values are live
/// than there are registers. What `plan` has moved by now holds none.
pub(super) fn route_to_slots(round: &Round, plan: &mut PlanBuilder) {
    let mut router = ParamRouter::new(round, plan);
    router.route_block_entry_excess();
    router.route_edge_argument_excess();
    router.route_interior_excess();
    router.commit(plan);
}

/// Puts every parameter that only passes a value on to one the plan puts in a slot, in that slot.
///
/// A join of a loop whose variable lives in a slot has such a one: some ways into the join leave
/// the variable alone, some write it, and the join hands it to the loop's own. In a register
/// it would be loaded on the way in and stored to the same slot on the way out.
pub(super) fn route_feeders(round: &Round, plan: &mut PlanBuilder) {
    if plan.slot_params().is_empty() {
        return;
    }
    let req = round.req;
    let mut passed: BTreeMap<(BlockId, u32), Vec<ClassId>> = BTreeMap::new();
    for block in &req.func.blocks {
        let terminator = block.ops.last().expect("block must have terminator");
        let dests = terminator_arg_destinations(terminator);
        for (dest, class) in dests.into_iter().zip(terminator_arg_classes(terminator)) {
            let class = req.egraph.find_immutable(class);
            passed.entry(dest).or_default().push(class);
        }
    }
    // One that moves can make a feeder of another, in a join ahead of it.
    let mut again = true;
    while again {
        again = false;
        for &vreg in round.params.keys() {
            if plan.victims().contains(vreg) {
                continue;
            }
            if let Some(slot) = slot_fed_by(round, plan, vreg, &passed) {
                trace::fired("feeder-in-slot");
                move_to_slot(round, vreg, slot, plan);
                again = true;
            }
        }
    }
}

/// Returns the slot that `vreg` can live in with the parameter it is passed on to.
///
/// Nothing may read `vreg` but the jump at the end of its block. From the edges that fill the
/// slot for it, every path then leads to the other parameter's block, which fills the slot
/// again, so the one thing that could still want the old value is the block itself.
///
/// It pays where the other parameter's value is among those that `vreg` gets, which `passed`
/// has for each parameter. That edge then has nothing to do.
fn slot_fed_by(
    round: &Round,
    plan: &PlanBuilder,
    vreg: VReg,
    passed: &BTreeMap<(BlockId, u32), Vec<ClassId>>,
) -> Option<i64> {
    let (req, uses) = (round.req, round.uses(vreg));
    let [(block, pidx, block_idx)] = round.params[&vreg].positions[..] else {
        return None;
    };
    if uses.def_block.is_some() || uses.blocks != [block_idx] {
        return None;
    }
    let jump = req.func.blocks[block_idx].ops.last()?;
    if !matches!(jump, EffectfulOp::Jump { .. }) {
        return None;
    }
    let dests = terminator_arg_destinations(jump);
    let fed: Vec<(BlockId, u32)> = terminator_arg_operands(&req.schedules[block_idx])
        .into_iter()
        .filter(|&(_, arg)| arg == vreg)
        .map(|(arg_idx, _)| dests[arg_idx as usize])
        .collect();
    if fed.len() != uses.in_block(block_idx).count() {
        return None;
    }
    let in_slots: Vec<i64> = fed
        .iter()
        .map(|dest| Some(plan.slot_params().get(dest)?.slot))
        .collect::<Option<_>>()?;
    let got = passed.get(&(block, pidx))?;
    in_slots.into_iter().find(|&slot| {
        let sharing = || plan.slot_params().iter().filter(|(_, p)| p.slot == slot);
        let read_here =
            |p: &SlotSpilledParamInfo| round.uses(p.vreg).in_block(block_idx).next().is_some();
        let arrives = |position: &(BlockId, u32)| {
            let class = req.block_param_map.get(position);
            class.is_some_and(|&class| got.contains(&req.egraph.find_immutable(class)))
        };
        sharing().all(|(_, p)| !read_here(p)) && sharing().any(|(position, _)| arrives(position))
    })
}

/// Every parameter position one VReg names.
///
/// A VReg can name parameters of several blocks, and two parameters of one block
/// can share an e-class. It is one value either way and gets one slot. With a slot
/// per position, its reloads would read one while predecessors stored to another.
pub(super) struct ParamGroup {
    reg_class: RegClass,
    class: ClassId,
    /// Each block's id, the parameter index and the block's index.
    positions: Vec<(BlockId, u32, usize)>,
}

/// The parameters that are not in a slot yet, by the VReg that holds each.
pub(super) fn collect_params(req: &SplitRequest) -> BTreeMap<VReg, ParamGroup> {
    let mut groups: BTreeMap<VReg, ParamGroup> = BTreeMap::new();
    for (block_idx, block) in req.func.blocks.iter().enumerate() {
        for (pidx, ty) in (0u32..).zip(&block.param_types) {
            if req.slot_params.contains_key(&(block.id, pidx)) {
                continue;
            }
            let Some(&class) = req.block_param_map.get(&(block.id, pidx)) else {
                continue;
            };
            // The VReg the block itself reads. Where one class names several, the
            // class map alone can answer with another block's, and the reloads
            // would then go to a VReg this block never mentions.
            let Some(vreg) = resolve_block_param_vreg(
                block,
                pidx,
                block_idx,
                &req.schedules[block_idx],
                req.egraph,
                req.class_to_vreg,
                req.block_param_map,
            ) else {
                continue;
            };
            let group = groups.entry(vreg).or_insert_with(|| ParamGroup {
                reg_class: ty.reg_class(),
                class: req.egraph.find_immutable(class),
                positions: Vec::new(),
            });
            group.positions.push((block.id, pidx, block_idx));
        }
    }
    groups
}

/// Whether `vreg` names parameters that can live in one slot without changing what the
/// program computes.
///
/// All its positions have to be in one block. A shared e-class is one expression, and the
/// parameters of two blocks can share one while holding different values at their entries.
///
/// And every use has to follow the stores that fill the slot, which are on the
/// edges into the parameter's block. The block defining an aliased value is the
/// exception, since it keeps the value in a register.
pub(super) fn fits_a_slot(round: &Round, vreg: VReg) -> bool {
    let Some(group) = round.params.get(&vreg) else {
        return false;
    };
    let (block, _, block_idx) = group.positions[0];
    let uses = round.uses(vreg);
    group.positions.iter().all(|position| position.0 == block)
        && uses
            .blocks
            .iter()
            .all(|&used| uses.def_block == Some(used) || round.req.dom.dominates(block_idx, used))
}

/// Plans the reloads and the predecessors' stores of a parameter that [`fits_a_slot`], in `slot`.
pub(super) fn move_to_slot(round: &Round, vreg: VReg, slot: i64, plan: &mut PlanBuilder) {
    let group = &round.params[&vreg];
    let uses = round.uses(vreg);
    // Its uses there read the value before the edge, and reloading them would
    // point the predecessor's own store at the slot it is about to fill.
    debug_assert!(
        !group.positions.iter().any(|p| uses.def_block == Some(p.2)),
        "'{}': {vreg:?} is a parameter of the block that defines it",
        round.req.func.name,
    );
    let load = Op::Pseudo(PseudoOp::spill_load(slot, group.reg_class));
    for &block in &uses.blocks {
        if uses.def_block != Some(block) {
            let schedule = &round.req.schedules[block];
            plan.reload_runs(vreg, Some(group.class), &load, (block, schedule), uses);
        }
    }
    for &(block, pidx, block_idx) in &group.positions {
        let info = SlotSpilledParamInfo {
            vreg,
            slot,
            reg_class: group.reg_class,
            block_idx,
        };
        plan.put_param_in_slot((block, pidx), info);
    }
    plan.claim(vreg);
}

struct ParamRouter<'a> {
    round: &'a Round<'a>,
    groups: &'a BTreeMap<VReg, ParamGroup>,
    /// The parameters of each block that still hold a register.
    block_params: Vec<BTreeSet<VReg>>,
    /// What the plan moves already.
    evicted: VRegBitSet,
    /// The parameters to move, with the rule and the block that first asked.
    routed: BTreeMap<VReg, (&'static str, usize)>,
    /// The same parameters, to count those live at a point.
    in_slot: VRegBitSet,
}

impl<'a> ParamRouter<'a> {
    fn new(round: &'a Round<'a>, plan: &mut PlanBuilder) -> Self {
        let mut router = ParamRouter {
            round,
            groups: &round.params,
            block_params: vec![BTreeSet::new(); round.req.func.blocks.len()],
            evicted: plan.victims().clone(),
            routed: BTreeMap::new(),
            in_slot: VRegBitSet::default(),
        };
        // Those hold no register, and must not be picked as a victim or given a second slot.
        for info in round.req.slot_params.values() {
            plan.claim(info.vreg);
        }
        for (&vreg, group) in &round.params {
            for &(block, pidx, block_idx) in &group.positions {
                if !plan.has_param_in_slot((block, pidx)) {
                    router.block_params[block_idx].insert(vreg);
                }
            }
        }
        router
    }

    /// Whether `vreg` can move to a slot ([`fits_a_slot`]) and the plan does not move it
    /// already. Every rule asks this, and none decides it alone.
    fn routable(&self, vreg: VReg) -> bool {
        !self.evicted.contains(vreg) && fits_a_slot(self.round, vreg)
    }

    /// Routes `vreg`, and returns whether it was not routed already.
    fn route(&mut self, vreg: VReg, rule: &'static str, block_idx: usize) -> bool {
        let is_new = !self.routed.contains_key(&vreg);
        self.routed.entry(vreg).or_insert((rule, block_idx));
        self.in_slot.insert(vreg);
        is_new
    }

    /// Routes each XMM parameter live past a call, or past machine code that overwrites XMM
    /// registers.
    ///
    /// A SysV call takes every XMM register, so the parameter interferes with all of
    /// them at the call and has no colour. A Win64 call leaves ten, and a parameter is
    /// routed there too. One the call reads last is not in its way
    /// (`interference::clobber_exempt_operands`).
    fn route_xmm_live_at_calls(&mut self) {
        let candidates: BTreeSet<VReg> = self
            .groups
            .iter()
            .filter(|&(&vreg, group)| group.reg_class == RegClass::XMM && self.routable(vreg))
            .map(|(&vreg, _)| vreg)
            .collect();
        for vreg in self.live_past_xmm_clobbers(&candidates) {
            let block_idx = self.groups[&vreg].positions[0].2;
            self.route(vreg, "XMM live across a call", block_idx);
        }
    }

    /// The `candidates` some instruction that overwrites XMM registers has to preserve.
    fn live_past_xmm_clobbers(&self, candidates: &BTreeSet<VReg>) -> BTreeSet<VReg> {
        let req = self.round.req;
        let takes_xmm = |op: &Op| clobbered_registers(op).iter().any(|reg: Reg| reg.is_xmm());
        let mut found = BTreeSet::new();
        if candidates.is_empty() {
            return found;
        }
        for (schedule, live_out) in req.schedules.iter().zip(&req.liveness.live_out) {
            if !schedule.iter().any(|inst| takes_xmm(&inst.op)) {
                continue;
            }
            let mut live: BTreeSet<VReg> = candidates
                .iter()
                .copied()
                .filter(|v| live_out.contains(v.0 as usize))
                .collect();
            for inst in schedule.iter().rev() {
                if takes_xmm(&inst.op) {
                    found.extend(live.iter().copied());
                }
                // A parameter holds its register from the block's entry, wherever the
                // scheduler put its marker.
                if !inst.op.is_param_marker() {
                    live.remove(&inst.dst);
                } else if candidates.contains(&inst.dst) {
                    live.insert(inst.dst);
                }
                live.extend(inst.operands.iter().filter(|v| candidates.contains(v)));
            }
        }
        found
    }

    /// Routes the parameters a block has beyond what their class can hold at its
    /// entry.
    ///
    /// The phi copies write a block's parameters at once, so they all interfere. No
    /// spill elsewhere narrows that clique.
    ///
    /// The room is the budget less whatever else the block names before its last
    /// parameter marker. Those values live and die among the markers, where a spill
    /// of one puts its reload in the same place. Everything live further into the
    /// block is an ordinary value `victims` can move, and counting those here would
    /// route every parameter as soon as they filled the budget.
    fn route_block_entry_excess(&mut self) {
        let is_param = |op: &Op| matches!(op, Op::Pure(PureOp::BlockParam(..)));
        for (block_idx, schedule) in self.round.req.schedules.iter().enumerate() {
            let params = &self.block_params[block_idx];
            if params.is_empty() {
                continue;
            }
            let markers = schedule
                .iter()
                .rposition(|inst| is_param(&inst.op))
                .map_or(0, |last| last + 1);
            let others: BTreeSet<VReg> = schedule[..markers]
                .iter()
                .flat_map(|inst| {
                    let defines = !inst.op.has_no_result() && !is_param(&inst.op);
                    let dst = defines.then_some(inst.dst);
                    dst.into_iter().chain(inst.operands.iter().copied())
                })
                .filter(|v| !params.contains(v))
                .collect();
            let mut by_cost: Vec<VReg> = params
                .iter()
                .copied()
                .filter(|&vreg| self.routable(vreg))
                .collect();
            by_cost.sort_by_key(|&vreg| (self.round.uses(vreg).cost, vreg));
            for budget in [&self.round.gpr, &self.round.xmm] {
                let taken = others
                    .iter()
                    .filter(|&&v| self.round.is_of_class(v, budget.class))
                    .count();
                let room = (budget.for_block_params() as usize).saturating_sub(taken);
                let holding: Vec<VReg> = by_cost
                    .iter()
                    .copied()
                    .filter(|v| self.groups[v].reg_class == budget.class)
                    .filter(|v| !self.routed.contains_key(v))
                    .collect();
                for &vreg in &holding[..holding.len().saturating_sub(room)] {
                    self.route(vreg, "block entry over budget", block_idx);
                }
            }
        }
    }

    /// Routes parameters so that no edge passes more arguments than their class can
    /// hold.
    ///
    /// An edge's phi copies are one parallel copy, so all its arguments are live at
    /// the terminator. The parameters they feed can be spread over blocks that are
    /// each within budget. `victims` cannot help: the terminator reads these values,
    /// so a reload lands right in front of it and is live there too.
    fn route_edge_argument_excess(&mut self) {
        let req = self.round.req;
        let param_at: BTreeMap<(BlockId, u32), VReg> = self
            .groups
            .iter()
            .flat_map(|(&vreg, group)| group.positions.iter().map(move |p| ((p.0, p.1), vreg)))
            .collect();
        for (block_idx, block) in req.func.blocks.iter().enumerate() {
            let dests =
                terminator_arg_destinations(block.ops.last().expect("block must have terminator"));
            let args = terminator_arg_operands(&req.schedules[block_idx]);
            for budget in [&self.round.gpr, &self.round.xmm] {
                // One value passed to two parameters occupies one register.
                let live: BTreeSet<VReg> = args
                    .iter()
                    .map(|&(_, vreg)| vreg)
                    .filter(|&vreg| self.round.is_of_class(vreg, budget.class))
                    .collect();
                let Some(excess) = live
                    .len()
                    .checked_sub(budget.for_block_params() as usize + 1)
                else {
                    continue;
                };
                let excess = excess + 1;

                // An argument gives up its register only when every position it feeds
                // is routed. `None` marks one that has a position which cannot be.
                let mut feeds: BTreeMap<VReg, Option<BTreeSet<VReg>>> = live
                    .iter()
                    .map(|&arg| (arg, Some(BTreeSet::new())))
                    .collect();
                for &(arg_idx, arg) in &args {
                    let Some(params) = feeds.get_mut(&arg) else {
                        continue;
                    };
                    let param = dests
                        .get(arg_idx as usize)
                        .and_then(|dest| param_at.get(dest).copied())
                        .filter(|&param| {
                            self.groups[&param].reg_class == budget.class
                                && self.reaches_every_path(arg, block_idx)
                                && self.routable(param)
                        });
                    match (param, params.as_mut()) {
                        (Some(param), Some(params)) => {
                            params.insert(param);
                        }
                        _ => *params = None,
                    }
                }
                let mut by_cost: Vec<(u64, VReg, BTreeSet<VReg>)> = feeds
                    .into_iter()
                    .filter_map(|(arg, params)| Some((arg, params?)))
                    .filter(|(_, params)| !params.iter().all(|p| self.routed.contains_key(p)))
                    .map(|(arg, params)| {
                        let costs = params.iter().map(|&p| self.round.uses(p).cost);
                        (costs.fold(0, u64::saturating_add), arg, params)
                    })
                    .collect();
                by_cost.sort_unstable();
                for (_, _, params) in by_cost.into_iter().take(excess) {
                    for param in params {
                        self.route(param, "edge arguments over budget", block_idx);
                    }
                }
            }
        }
    }

    /// Whether `vreg` holds its value at the end of `block_idx` on every path there.
    /// The store into a slot would otherwise read a register nothing wrote.
    fn reaches_every_path(&self, vreg: VReg, block_idx: usize) -> bool {
        self.round.uses(vreg).def_block == Some(block_idx)
            || self.round.req.liveness.live_in[block_idx].contains(vreg.0 as usize)
    }

    /// Routes parameters where a point between their block and their last use has
    /// more values than registers.
    fn route_interior_excess(&mut self) {
        let req = self.round.req;
        let classes: [&ClassBudget; 2] = [&self.round.gpr, &self.round.xmm];
        for (block_idx, schedule) in req.schedules.iter().enumerate() {
            if schedule.is_empty() {
                continue;
            }
            let live_out = &req.liveness.live_out[block_idx];
            let pressures =
                pressures_only(schedule, live_out, classes, &self.evicted, req.arg_locs);
            let overfull = |(pressure, class): (&Vec<u32>, &ClassBudget)| {
                pressure.iter().any(|&p| p > class.for_block_params())
            };
            if !pressures.iter().zip(classes).any(overfull) {
                continue;
            }
            let live = live_before(schedule, live_out, req.arg_locs);
            for (class, pressure) in classes.into_iter().zip(&pressures) {
                for (point, &held) in pressure.iter().enumerate() {
                    if held <= class.for_block_params() {
                        continue;
                    }
                    let read_here = schedule.get(point).map_or(&[][..], |i| &i.operands);
                    // One routed for an earlier point is in its slot here.
                    let gone = in_slots(class, &live[point], &self.in_slot, schedule.get(point));
                    let excess = (held - class.for_block_params()).saturating_sub(gone);
                    if excess == 0 {
                        continue;
                    }
                    let movable: Vec<VReg> = live[point]
                        .iter()
                        .filter(|v| self.round.is_of_class(*v, class.class))
                        .filter(|v| !read_here.contains(v) && !self.evicted.contains(*v))
                        .collect();
                    self.relieve_point(&movable, excess as usize, block_idx);
                }
            }
        }
    }

    /// Routes the parameters among the cheapest values to move out of one overfull
    /// point.
    ///
    /// `movable` is what is live there and not read there. `victims` can move what is
    /// not a parameter, so both kinds are ranked by cost, the cheapest `excess` are
    /// taken, and the parameters among those are routed. A tie goes to the other
    /// kind, which moves only where this point needs it.
    fn relieve_point(&mut self, movable: &[VReg], excess: usize, block_idx: usize) {
        let mut candidates: Vec<(u64, bool, VReg)> = movable
            .iter()
            .filter(|v| !self.in_slot.contains(**v))
            .filter_map(|&vreg| {
                let uses = self.round.uses(vreg);
                if self.groups.contains_key(&vreg) {
                    return self.routable(vreg).then_some((uses.cost, true, vreg));
                }
                Some((uses.cost_to_move(), false, vreg))
            })
            .collect();
        if excess < candidates.len() {
            candidates.select_nth_unstable(excess);
        }
        for (_, is_param, vreg) in candidates.into_iter().take(excess) {
            if is_param {
                self.route(vreg, "live where only parameters can go", block_idx);
            }
        }
    }

    fn commit(self, plan: &mut PlanBuilder) {
        for (&vreg, (rule, block_idx)) in &self.routed {
            if self.round.traced() {
                tracing::debug!(
                    target: "blitz::split",
                    "[{}] route {vreg:?} (param of block {}) through a slot: {rule} at block {block_idx}",
                    self.round.req.func.name,
                    self.groups[&vreg].positions[0].2,
                );
            }
            let slot = plan.slot_for(vreg);
            move_to_slot(self.round, vreg, slot, plan);
        }
    }
}
