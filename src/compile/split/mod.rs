//! Pressure-driven live-range splitting.
//!
//! Runs on the ordered schedules, before the colouring that `-O1` allocates with.
//! Where more values are live than a class has registers, [`plan_splits`] picks
//! some to leave the register file: a value that costs nothing to recompute is
//! emitted again at each use, and any other is stored to a frame slot after its
//! definition and reloaded at each use. [`apply_plan_to`] commits the plan.
//!
//! - `liveness`: what is live at each instruction, and the pressure it makes
//! - `victims`: relieving one overfull point
//! - `params`: block parameters that have to live in a slot
//! - `plan`: the plan, how it is built and how it is applied

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::EGraph;
use crate::egraph::cost::CostModel;
use crate::egraph::extract::{ClassVRegMap, ExtractionResult, VReg};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op};
use crate::ir::types::Type;
use crate::regalloc::coloring::{allocatable_caller_saved_gprs, available_colors};
use crate::regalloc::global_liveness::GlobalLiveness;
use crate::regalloc::interference::{clobbered_registers, gathers_operands};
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
mod victims;

#[cfg(test)]
mod tests;

pub(super) use plan::{BlockParamSlotMap, SlotSpilledParamInfo, SplitPlan, apply_plan_to};

use liveness::{call_crossing_overshoot, first_overshoot, pressure_of};
use plan::PlanBuilder;
use victims::{BlockScan, Overshoot, SplitScope, relieve};

/// How many times the caller re-plans splits before giving up.
///
/// Each round takes at least one value out of the worst point of some block, so
/// this only has to exceed the deepest overshoot seen in practice, 18 GPRs. It
/// turns a splitter that fails to converge into an error instead of a hang.
pub(super) const MAX_SPLIT_ROUNDS: usize = 48;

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
    /// How many callee-saved registers to leave out of the count of values
    /// allowed to live across a call. Zero is the machine's own limit. A caller
    /// whose colouring failed with nothing left over that limit asks for more.
    pub call_crossing_reserve: u32,
    /// The block parameters earlier rounds moved to a slot.
    pub slot_params: &'a BlockParamSlotMap,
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
            req,
        }
    }

    fn is_of_class(&self, vreg: VReg, class: RegClass) -> bool {
        self.vreg_classes.get(&vreg) == Some(&class)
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

/// Plans splits for the overfull points of one block: the first with more values
/// live than registers, and the worst that takes registers away.
fn relieve_block(round: &Round, block_idx: usize, plan: &mut PlanBuilder) {
    let req = round.req;
    let schedule = &req.schedules[block_idx];
    let scan = BlockScan::new(round, block_idx);
    let gpr_pressure = pressure_of(&round.gpr, &scan, plan.victims());
    let xmm_pressure = pressure_of(&round.xmm, &scan, plan.victims());

    // GPR values that can stay live across a call.
    let callee_saved = round
        .gpr
        .budget
        .saturating_sub(allocatable_caller_saved_gprs().count() as u32 + req.call_crossing_reserve);
    if round.traced() {
        tracing::debug!(
            target: "blitz::split",
            "[{}] block {block_idx}: gpr_budget={} xmm_budget={} callee_saved_budget={callee_saved}\n{}",
            req.func.name,
            round.gpr.budget,
            round.xmm.budget,
            format::pressure(schedule, &gpr_pressure, &xmm_pressure, &scan.live, &round.vreg_classes),
        );
    }

    let gpr = first_overshoot(&round.gpr, &gpr_pressure);
    let xmm = first_overshoot(&round.xmm, &xmm_pressure);
    // The larger excess first, and XMM on a tie.
    let worst = match (gpr, xmm) {
        (Some(gpr), Some(xmm)) if gpr.excess > xmm.excess => Some(gpr),
        (gpr, xmm) => xmm.or(gpr),
    };
    if let Some(overshoot) = worst {
        relieve(round, &scan, overshoot, plan);
    }

    // A value live across an instruction that takes registers away has only the
    // others to sit in. A call takes every caller-saved one, a division RAX and
    // RDX, a variable shift RCX, and machine code what it says. The allocator makes a
    // phantom interfere at each of these, so leaving one out would relieve a
    // different graph than it colours.
    let gpr_left = |op: &Op| -> Option<u32> {
        if op.is_call() {
            return Some(callee_saved);
        }
        left_after(&round.gpr, op)
    };
    if let Some(overshoot) = call_crossing_overshoot(&round.gpr, &scan, gpr_left) {
        trace::fired("spill-across-call");
        relieve(round, &scan, overshoot, plan);
    }
    // Every XMM register is caller-saved, so none is left across a call.
    let xmm_left = |op: &Op| left_after(&round.xmm, op);
    if let Some(overshoot) = call_crossing_overshoot(&round.xmm, &scan, xmm_left) {
        trace::fired("xmm-across-call");
        relieve(round, &scan, overshoot, plan);
    }
}

/// How many registers of the class still hold what they did once `op` has run, or
/// `None` when it takes none away.
fn left_after(class: &ClassBudget, op: &Op) -> Option<u32> {
    let taken = clobbered_registers(op).of_class(class.class).len() as u32;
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
