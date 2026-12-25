//! Pressure-driven live-range splitting.
//!
//! Runs on the ordered schedules, before the colouring that `-O1` allocates with.
//! Where more values are live than a class has registers, [`plan_splits`] picks
//! some to leave the register file: a value that costs nothing to recompute is
//! emitted again at each use, and any other is stored to a frame slot after its
//! definition and reloaded at each use. [`apply_plan_to`] commits the plan.
//!
//! - `liveness`: what is live at each instruction, and the pressure it makes
//! - `uses`: how each value is used, and what moving it costs
//! - `victims`: relieving one overfull point
//! - `params`: block parameters that have to live in a slot
//! - `plan`: the plan, how it is built and how it is applied

use crate::x86::abi::SCRATCH_GPR;
use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::EGraph;
use crate::egraph::cost::CostModel;
use crate::egraph::extract::{ClassVRegMap, ExtractionResult, VReg};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op};
use crate::ir::types::Type;
use crate::regalloc::coloring::available_colors;
use crate::regalloc::global_liveness::GlobalLiveness;
use crate::regalloc::interference::{clobbered_registers, gathers_operands};
use crate::regalloc::liveness::compute_liveness_excluding;
use crate::regalloc::{SlotAllocator, VRegBitSet, build_vreg_classes_from_all_blocks};
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;
use crate::x86::abi::ArgLoc;
use crate::x86::reg::RegClass;

use super::cfg::DomOrder;
use super::ir_passes::BlockParamClasses;

mod format;
mod liveness;
mod params;
mod plan;
mod uses;
mod victims;

#[cfg(test)]
mod tests;

pub(super) use plan::{BlockParamSlotMap, SlotSpilledParamInfo, SplitPlan, apply_plan_to};

use liveness::{Count, Sweep, call_crossing_overshoot, pressure_of};
use plan::PlanBuilder;
use uses::{Uses, collect_uses};
use victims::{BlockScan, Overshoot, SplitScope, relieve};

/// How many times the caller re-plans splits before giving up.
///
/// With [`points_in_round`] this is some 30,000 points of a block. The limit leaves a function
/// the splitter does not converge on to the allocator's own spilling.
pub(super) const MAX_SPLIT_ROUNDS: usize = 48;

/// How many points of each block a round relieves that may not need it, after `relieved` in
/// earlier ones.
///
/// Those are the points that are overfull only with the instruction's result, which may take
/// the register of an operand. The colouring that follows a round then often fits with some
/// of them left, and what was spilled for those was spilled for nothing. Going one point at a time measures and colours the function again for each,
/// which a block with thousands cannot afford. A quarter of what is relieved already keeps
/// what is spilled for nothing to about a quarter, and the rounds to the logarithm.
pub(super) fn points_in_round(relieved: usize) -> usize {
    (relieved / 4).max(1)
}

/// What the splitter reads.
pub(super) struct SplitRequest<'a> {
    pub func: &'a Function,
    /// The dominator tree. Splitting rewrites schedules and never blocks, so one
    /// tree serves every round.
    pub dom: &'a DomOrder,
    pub egraph: &'a EGraph,
    pub extraction: &'a ExtractionResult,
    pub cost_model: &'a CostModel,
    pub block_param_map: &'a BlockParamClasses,
    pub arg_locs: &'a [ArgLoc],
    /// How deep in loops each VReg is defined. Absent means outside every loop.
    pub loop_depths: &'a BTreeMap<VReg, u32>,
    /// Each block's instructions, by block index.
    pub schedules: &'a [Vec<ScheduledInst>],
    pub class_to_vreg: &'a ClassVRegMap,
    pub liveness: &'a GlobalLiveness,
    pub gpr_budget: u32,
    pub xmm_budget: u32,
    /// Call arguments the allocator keeps in slots where they do not fit
    /// (`CallArgVRegs::on_stack`). A reload of one would need a register at the call.
    pub stack_args: &'a VRegBitSet,
    /// How many points of each block to relieve that may not need it ([`points_in_round`]).
    pub points: usize,
    /// How many callee-saved registers to leave out of the count of values
    /// allowed to live across a call. Zero is the machine's own limit. A caller
    /// whose colouring failed with nothing left over that limit asks for more.
    pub call_crossing_reserve: u32,
    /// The block parameters earlier rounds moved to a slot.
    pub slot_params: &'a BlockParamSlotMap,
}

/// Whether some point has more values live than there are registers, so that no colouring
/// exists. Those of `stack_args` need none.
pub(super) fn cannot_colour(
    schedules: &[Vec<ScheduledInst>],
    liveness: &GlobalLiveness,
    stack_args: &VRegBitSet,
    frame_pointer: bool,
) -> bool {
    let classes = build_vreg_classes_from_all_blocks(schedules);
    let class_of = |v: usize| classes.get(&VReg(v as u32)).copied();
    let in_slots = stack_args.iter().map(|v| v.0 as usize).collect();
    schedules
        .iter()
        .zip(&liveness.live_out)
        .any(|(schedule, live_out)| {
            let live = compute_liveness_excluding(schedule, live_out, &in_slots);
            live.live_at.iter().any(|at| {
                [RegClass::GPR, RegClass::XMM].into_iter().any(|class| {
                    let registers = available_colors(class, frame_pointer) as usize;
                    at.len() > registers
                        && at.iter().filter(|&v| class_of(v) == Some(class)).count() > registers
                })
            })
        })
}

/// The registers one class offers, and the values that want them.
struct ClassBudget {
    class: RegClass,
    budget: u32,
    /// The function's VRegs of this class.
    members: VRegBitSet,
}

impl ClassBudget {
    /// The budget where a jump passes values to block parameters. The allocator cannot
    /// relieve a jump wider than the register file, so a budget `BLITZ_STRESS` raised
    /// does not count there.
    fn for_block_params(&self) -> u32 {
        self.budget.min(available_colors(self.class, false))
    }
}

/// What every decision of one planning round reads.
struct Round<'a> {
    req: &'a SplitRequest<'a>,
    /// The allocator's own classification, over every block: a value live
    /// *through* a block appears in none of its instructions.
    vreg_classes: BTreeMap<VReg, RegClass>,
    gpr: ClassBudget,
    xmm: ClassBudget,
    /// How each VReg is used, by its number.
    uses: Vec<Uses>,
}

impl<'a> Round<'a> {
    fn new(req: &'a SplitRequest<'a>, next_vreg: u32) -> Self {
        assert_eq!(
            req.func.blocks.len(),
            req.schedules.len(),
            "'{}': one schedule per block",
            req.func.name
        );
        let vreg_classes = build_vreg_classes_from_all_blocks(req.schedules);
        let class_budget = |class, budget| {
            let mut members = VRegBitSet::with_capacity(next_vreg as usize);
            members.extend(
                vreg_classes
                    .iter()
                    .filter(|&(_, &c)| c == class)
                    .map(|(&v, _)| v),
            );
            ClassBudget {
                class,
                budget,
                members,
            }
        };
        Round {
            gpr: class_budget(RegClass::GPR, req.gpr_budget),
            xmm: class_budget(RegClass::XMM, req.xmm_budget),
            vreg_classes,
            uses: collect_uses(req, next_vreg as usize),
            req,
        }
    }

    fn is_of_class(&self, vreg: VReg, class: RegClass) -> bool {
        self.vreg_classes.get(&vreg) == Some(&class)
    }

    fn uses(&self, vreg: VReg) -> &Uses {
        &self.uses[vreg.0 as usize]
    }

    fn loop_depth(&self, vreg: VReg) -> u32 {
        self.req.loop_depths.get(&vreg).copied().unwrap_or(0)
    }

    fn traced(&self) -> bool {
        trace::enabled_for("split", &self.req.func.name)
    }
}

/// Plans the splits one round makes.
///
/// `next_vreg` is the first unused VReg number. Every slot comes from `slots`, the
/// function's one allocator, so no number collides with another pass's.
pub(super) fn plan_splits(
    req: &SplitRequest,
    next_vreg: u32,
    slots: &mut SlotAllocator,
    vreg_types: &mut BTreeMap<VReg, Type>,
) -> SplitPlan {
    let round = Round::new(req, next_vreg);
    let mut plan = PlanBuilder::new(req.schedules.len(), next_vreg, slots, vreg_types);

    // What cannot live across a call leaves at every use in the function, so it goes first:
    // the rules after it then judge each point by what is left there.
    params::route_xmm_live_at_calls(&round, &mut plan);
    for block_idx in 0..req.schedules.len() {
        relieve_calls(&round, block_idx, &mut plan);
    }
    // Before the pressure below, which cannot move a parameter: its predecessors'
    // phi copies write it, so relieving one changes every predecessor.
    params::route_to_slots(&round, &mut plan);
    for (block_idx, schedule) in req.schedules.iter().enumerate() {
        if !schedule.is_empty() {
            relieve_block(&round, block_idx, &mut plan);
        }
    }

    let plan = plan.finish();
    if round.traced() {
        tracing::debug!(
            target: "blitz::split",
            "[{}] plan:\n{}", req.func.name, format::plan(&plan, slots),
        );
    }
    plan
}

/// Plans splits for the points of one block with more values live than registers.
fn relieve_block(round: &Round, block_idx: usize, plan: &mut PlanBuilder) {
    let req = round.req;
    let schedule = &req.schedules[block_idx];
    let scan = BlockScan::new(round, block_idx);
    if round.traced() {
        let gpr_pressure = pressure_of(&round.gpr, &scan, plan.victims());
        let xmm_pressure = pressure_of(&round.xmm, &scan, plan.victims());
        tracing::debug!(
            target: "blitz::split",
            "[{}] block {block_idx}: gpr_budget={} xmm_budget={}\n{}",
            req.func.name,
            round.gpr.budget,
            round.xmm.budget,
            format::pressure(schedule, &gpr_pressure, &xmm_pressure, &scan.live, &round.vreg_classes),
        );
    }

    relieve_points(round, &scan, plan);
}

/// Plans splits for the worst point of one block at an instruction that takes registers away.
fn relieve_calls(round: &Round, block_idx: usize, plan: &mut PlanBuilder) {
    let req = round.req;
    let takes_any = |inst: &ScheduledInst| !clobbered_registers(&inst.op).is_empty();
    if !req.schedules[block_idx].iter().any(takes_any) {
        return;
    }
    let scan = BlockScan::new(round, block_idx);
    // A value live across an instruction that takes registers away has only the
    // others to sit in. A call takes its convention's caller-saved ones, a division RAX and
    // RDX, a variable shift RCX, and machine code what it says. The allocator makes a
    // phantom interfere at each of these, so leaving one out would relieve a
    // different graph than it colours.
    let gpr_left = |op: &Op| -> Option<u32> {
        let reserve = if op.is_call() {
            req.call_crossing_reserve
        } else {
            0
        };
        Some(left_after(&round.gpr, op)?.saturating_sub(reserve))
    };
    if let Some(overshoot) = call_crossing_overshoot(&round.gpr, &scan, plan.victims(), gpr_left) {
        trace::fired("spill-across-call");
        relieve(round, &scan, overshoot, plan);
    }
    let xmm_left = |op: &Op| left_after(&round.xmm, op);
    if let Some(overshoot) = call_crossing_overshoot(&round.xmm, &scan, plan.victims(), xmm_left) {
        trace::fired("xmm-across-call");
        relieve(round, &scan, overshoot, plan);
    }
}

/// Relieves points of a block that have more values live than registers, from its start on:
/// each one that is sure to need it, and where there is none, as many of the others as the
/// round allows ([`points_in_round`]).
///
/// What leaves for one point is gone from the later ones it was live at, so each is judged
/// by what is left there.
fn relieve_points(round: &Round, scan: &BlockScan, plan: &mut PlanBuilder) {
    let stack_args = round.req.stack_args;
    let mut gpr = Sweep::new(&round.gpr, scan, plan.victims(), stack_args);
    let mut xmm = Sweep::new(&round.xmm, scan, plan.victims(), stack_args);
    let mut any = false;
    for sweep in [&mut gpr, &mut xmm] {
        while let Some(overshoot) = sweep.next(Count::Live) {
            let victims = relieve(round, scan, overshoot, plan);
            any |= !victims.is_empty();
            sweep.pass(scan, overshoot, &victims);
        }
        sweep.restart();
    }
    if any {
        return;
    }
    let mut left = round.req.points;
    while left > 0 {
        // The larger excess first, and XMM on a tie.
        let (sweep, overshoot) = match (gpr.next(Count::WithResult), xmm.next(Count::WithResult)) {
            (Some(g), Some(x)) if g.excess > x.excess => (&mut gpr, g),
            (Some(g), None) => (&mut gpr, g),
            (_, Some(x)) => (&mut xmm, x),
            (None, None) => return,
        };
        let victims = relieve(round, scan, overshoot, plan);
        left -= usize::from(!victims.is_empty());
        sweep.pass(scan, overshoot, &victims);
    }
}

/// How many registers of the class still hold what they did once `op` has run, or
/// `None` when it takes none away.
fn left_after(class: &ClassBudget, op: &Op) -> Option<u32> {
    let mut taken = clobbered_registers(op).of_class(class.class);
    // No value is ever in the scratch register.
    taken.remove(SCRATCH_GPR);
    let taken = taken.len() as u32;
    (taken > 0).then(|| class.budget.saturating_sub(taken))
}

/// The call arguments of one block, and the operands of its machine code.
fn call_args(schedule: &[ScheduledInst]) -> BTreeSet<VReg> {
    schedule
        .iter()
        .filter(|inst| gathers_operands(&inst.op))
        .flat_map(|inst| inst.operands.iter().copied())
        .collect()
}

/// Every `(instruction, operand)` position of `schedule` that reads `vreg`.
fn uses_of(schedule: &[ScheduledInst], vreg: VReg) -> impl Iterator<Item = (usize, usize)> + '_ {
    schedule
        .iter()
        .enumerate()
        .flat_map(move |(inst_idx, inst)| {
            inst.operands
                .iter()
                .enumerate()
                .filter(move |&(_, &operand)| operand == vreg)
                .map(move |(operand_idx, _)| (inst_idx, operand_idx))
        })
}

/// The canonical class a value belongs to, for the segments of its reloads.
type ValueClass = Option<ClassId>;
