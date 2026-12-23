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

use crate::compile::barrier::{terminator_arg_destinations, terminator_arg_operands};
use crate::compile::cfg::{block_loop_depths, resolve_block_param_vreg};
use crate::egraph::extract::VReg;
use crate::ir::effectful::BlockId;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::regalloc::interference::clobbered_registers;
use crate::x86::reg::{Reg, RegClass};

use super::liveness::{live_before, pressures_only};
use super::plan::{PlanBuilder, SlotSpilledParamInfo};
use super::{ClassBudget, Round, call_args, uses_of};

/// Plans a slot for every parameter that cannot keep a register.
pub(super) fn route_to_slots(round: &Round, plan: &mut PlanBuilder) {
    let mut router = ParamRouter::new(round, plan);
    router.route_xmm_live_at_calls();
    router.route_block_entry_excess();
    router.route_edge_argument_excess();
    router.route_interior_excess();
    router.commit(plan);
}

/// Every parameter position one VReg names.
///
/// A VReg can name parameters of several blocks, and two parameters of one block
/// can share an e-class. It is one value either way and gets one slot. With a slot
/// per position, its reloads would read one while predecessors stored to another.
struct ParamGroup {
    reg_class: RegClass,
    class: ClassId,
    /// Each block's id, the parameter index and the block's index.
    positions: Vec<(BlockId, u32, usize)>,
}

/// How a value is used, over the whole function.
#[derive(Default, Clone)]
struct Uses {
    /// What reloading it at every read would cost. A read counts 8 for each loop
    /// around it, a guess at the trip count. The order is all that matters: one
    /// level has to outweigh any number of reads a level further out.
    cost: u64,
    /// The blocks that read it, ascending.
    blocks: Vec<usize>,
    /// The block defining it, unless a `BlockParam` marker does.
    ///
    /// A parameter that passes a dominating definition straight through has no
    /// marker: it and that value are one VReg. Routing it moves the value, so the
    /// block defining it keeps it in a register, and every predecessor stores it.
    def_block: Option<usize>,
    /// It can be emitted again at each use for nothing.
    recomputable: bool,
}

struct ParamRouter<'a> {
    round: &'a Round<'a>,
    /// Indexed by VReg. This runs every split round, and a map node per value
    /// would be most of what those rounds spend.
    uses: Vec<Uses>,
    groups: BTreeMap<VReg, ParamGroup>,
    /// The parameters of each block that still hold a register.
    block_params: Vec<BTreeSet<VReg>>,
    /// The parameters to move, with the rule and the block that first asked.
    routed: BTreeMap<VReg, (&'static str, usize)>,
}

impl<'a> ParamRouter<'a> {
    fn new(round: &'a Round<'a>, plan: &mut PlanBuilder) -> Self {
        let mut router = ParamRouter {
            round,
            uses: collect_uses(round, plan.vreg_count()),
            groups: BTreeMap::new(),
            block_params: vec![BTreeSet::new(); round.req.func.blocks.len()],
            routed: BTreeMap::new(),
        };
        router.collect_params(plan);
        router
    }

    fn collect_params(&mut self, plan: &mut PlanBuilder) {
        let req = self.round.req;
        for (block_idx, block) in req.func.blocks.iter().enumerate() {
            for (pidx, ty) in (0u32..).zip(&block.param_types) {
                // Already in a slot, so it holds no register and must not be picked
                // as a victim or given a second slot.
                if let Some(info) = req.slot_params.get(&(block.id, pidx)) {
                    plan.claim(info.vreg);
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
                self.groups
                    .entry(vreg)
                    .or_insert_with(|| ParamGroup {
                        reg_class: ty.reg_class(),
                        class: req.egraph.find_immutable(class),
                        positions: Vec::new(),
                    })
                    .positions
                    .push((block.id, pidx, block_idx));
                self.block_params[block_idx].insert(vreg);
            }
        }
    }

    fn uses(&self, vreg: VReg) -> &Uses {
        &self.uses[vreg.0 as usize]
    }

    /// Whether `vreg` names parameters that can live in one slot without changing
    /// what the program computes. Every rule asks this, and none decides it alone.
    ///
    /// All its positions have to be in one block. A shared e-class is one
    /// expression, and the parameters of two blocks can share one while holding
    /// different values at their entries.
    ///
    /// And every use has to follow the stores that fill the slot, which are on the
    /// edges into the parameter's block. The block defining an aliased value is the
    /// exception, since it keeps the value in a register.
    fn routable(&self, vreg: VReg) -> bool {
        let Some(group) = self.groups.get(&vreg) else {
            return false;
        };
        let (block, _, block_idx) = group.positions[0];
        let uses = self.uses(vreg);
        group.positions.iter().all(|position| position.0 == block)
            && uses.blocks.iter().all(|&used| {
                uses.def_block == Some(used) || self.round.req.dom.dominates(block_idx, used)
            })
    }

    /// Routes `vreg`, and returns whether it was not routed already.
    fn route(&mut self, vreg: VReg, rule: &'static str, block_idx: usize) -> bool {
        let is_new = !self.routed.contains_key(&vreg);
        self.routed.entry(vreg).or_insert((rule, block_idx));
        is_new
    }

    /// Routes each XMM parameter live into a block with a call, or with machine code that
    /// overwrites XMM registers.
    ///
    /// A SysV call takes every XMM register, so the parameter interferes with all of
    /// them at the call and has no colour. A Win64 call leaves ten, and a parameter is
    /// routed there too.
    fn route_xmm_live_at_calls(&mut self) {
        let req = self.round.req;
        let takes_xmm = |op: &Op| clobbered_registers(op).iter().any(|reg: Reg| reg.is_xmm());
        let call_blocks: Vec<usize> = (0..req.schedules.len())
            .filter(|&block| req.schedules[block].iter().any(|inst| takes_xmm(&inst.op)))
            .collect();
        let routed: Vec<(VReg, usize)> = self
            .groups
            .iter()
            .filter(|&(&vreg, group)| {
                group.reg_class == RegClass::XMM
                    && call_blocks
                        .iter()
                        .any(|&block| req.liveness.live_in[block].contains(vreg.0 as usize))
                    && self.routable(vreg)
            })
            .map(|(&vreg, group)| (vreg, group.positions[0].2))
            .collect();
        for (vreg, block_idx) in routed {
            self.route(vreg, "XMM live across a call", block_idx);
        }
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
            by_cost.sort_by_key(|&vreg| (self.uses(vreg).cost, vreg));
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
                        let costs = params.iter().map(|&p| self.uses(p).cost);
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
        self.uses(vreg).def_block == Some(block_idx)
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
            let pressures = pressures_only(schedule, live_out, classes, req.arg_locs);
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
                    let movable: Vec<VReg> = live[point]
                        .iter()
                        .filter(|v| self.round.is_of_class(*v, class.class))
                        .filter(|v| !read_here.contains(v))
                        .collect();
                    self.relieve_point(
                        &movable,
                        (held - class.for_block_params()) as usize,
                        block_idx,
                    );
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
        // One routed for an earlier point is in its slot here.
        let is_routed = |v: &&VReg| self.routed.contains_key(v);
        let excess = excess.saturating_sub(movable.iter().filter(is_routed).count());
        let mut candidates: Vec<(u64, bool, VReg)> = movable
            .iter()
            .filter(|v| !is_routed(v))
            .filter_map(|&vreg| {
                let uses = self.uses(vreg);
                if self.groups.contains_key(&vreg) {
                    return self.routable(vreg).then_some((uses.cost, true, vreg));
                }
                Some((if uses.recomputable { 0 } else { uses.cost }, false, vreg))
            })
            .collect();
        candidates.sort_unstable();
        for (_, is_param, vreg) in candidates.into_iter().take(excess) {
            if is_param {
                self.route(vreg, "live where only parameters can go", block_idx);
            }
        }
    }

    /// Plans the slot, the reloads and the predecessors' stores of every routed
    /// parameter.
    fn commit(self, plan: &mut PlanBuilder) {
        let func = self.round.req.func;
        for (&vreg, (rule, block_idx)) in &self.routed {
            let group = &self.groups[&vreg];
            if self.round.traced() {
                tracing::debug!(
                    target: "blitz::split",
                    "[{}] route {vreg:?} (param of block {}) through a slot: {rule} at block {block_idx}",
                    func.name,
                    group.positions[0].2,
                );
            }
            let slot = plan.slot_for(vreg);
            let def_block = self.uses(vreg).def_block;
            // Its uses there read the value before the edge, and reloading them would
            // point the predecessor's own store at the slot it is about to fill.
            debug_assert!(
                !group.positions.iter().any(|p| def_block == Some(p.2)),
                "'{}': {vreg:?} is a parameter of the block that defines it",
                func.name,
            );
            for &block in &self.uses(vreg).blocks {
                if def_block != Some(block) {
                    self.reload_runs(vreg, slot, block, plan);
                }
            }
            for &(block, pidx, block_idx) in &group.positions {
                let info = SlotSpilledParamInfo {
                    vreg,
                    slot,
                    reg_class: group.reg_class,
                    block_idx,
                    value_alias: def_block.is_some(),
                };
                plan.put_param_in_slot((block, pidx), info);
            }
            plan.claim(vreg);
        }
    }

    /// Reloads `vreg` once for each run of consecutive instructions that read it.
    ///
    /// One reload over such a run holds a register exactly where a reload per use
    /// would. Over a gap it would hold one where nothing needs it, and the allocator
    /// could only spill it again. A call ends a run, since surviving it takes a
    /// callee-saved register.
    fn reload_runs(&self, vreg: VReg, slot: i64, block: usize, plan: &mut PlanBuilder) {
        let group = &self.groups[&vreg];
        let schedule = &self.round.req.schedules[block];
        let load = Op::Pseudo(PseudoOp::spill_load(slot, group.reg_class));
        let mut run: Option<(VReg, usize)> = None;
        for (inst, operand) in uses_of(schedule, vreg) {
            let reload = match run {
                Some((reload, last)) if inst <= last + 1 && !schedule[last].op.is_call() => reload,
                _ => plan.reload(vreg, Some(group.class), &load, block, inst),
            };
            run = Some((reload, inst));
            plan.rewrite((block, inst, operand), reload);
        }
    }
}

fn collect_uses(round: &Round, vreg_count: usize) -> Vec<Uses> {
    let req = round.req;
    let mut uses = vec![Uses::default(); vreg_count];
    let depths = block_loop_depths(req.func);
    for (block_idx, schedule) in req.schedules.iter().enumerate() {
        let weight = 8u64.pow(depths[block_idx].min(8));
        for inst in schedule {
            for operand in &inst.operands {
                let uses = &mut uses[operand.0 as usize];
                uses.cost = uses.cost.saturating_add(weight);
                if uses.blocks.last() != Some(&block_idx) {
                    uses.blocks.push(block_idx);
                }
            }
            let defined = &mut uses[inst.dst.0 as usize];
            defined.recomputable |= inst.op.is_rematerializable();
            if !matches!(inst.op, Op::Pure(PureOp::BlockParam(..))) && !inst.op.has_no_result() {
                defined.def_block = Some(block_idx);
            }
        }
    }
    // A call argument has to be live at its call, so it is never emitted again.
    for vreg in req.schedules.iter().flat_map(|sched| call_args(sched)) {
        uses[vreg.0 as usize].recomputable = false;
    }
    uses
}
