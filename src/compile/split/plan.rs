//! The splits of one round: building the plan and applying it.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use crate::compile::program_point::ProgramPoint;
use crate::egraph::extract::{ClassVRegMap, VReg};
use crate::ir::effectful::BlockId;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::regalloc::{SlotAllocator, SlotOwner, carry_vreg_type, first_unused_vreg, slot_bytes};
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;
use crate::x86::reg::RegClass;

use super::{ValueClass, uses_of};

/// The block parameters that live in a frame slot, by block and parameter index.
pub(in crate::compile) type BlockParamSlotMap = BTreeMap<(BlockId, u32), SlotSpilledParamInfo>;

/// A block parameter that lives in a frame slot. Every predecessor stores its
/// argument there, and every use reloads it.
#[derive(Debug, Clone)]
pub(in crate::compile) struct SlotSpilledParamInfo {
    pub vreg: VReg,
    pub slot: i64,
    pub reg_class: RegClass,
    pub block_idx: usize,
    /// The parameter shares an ordinary value's VReg and has no storage of its
    /// own. An argument equal to `vreg` is then the value arriving on a forward
    /// edge, where it would otherwise be the parameter arriving back on a back
    /// edge, with its slot already filled.
    pub value_alias: bool,
}

/// An operand that reads another VReg once the plan is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::compile) struct OperandRewrite {
    pub block: usize,
    pub inst: usize,
    pub operand: usize,
    pub to: VReg,
}

/// What one round changes. Every index is into the schedules as they were when
/// the plan was made.
#[derive(Default)]
pub(in crate::compile) struct SplitPlan {
    /// For each block, the instructions to insert, each before an index.
    pub insertions: Vec<Vec<(usize, ScheduledInst)>>,
    pub rewrites: Vec<OperandRewrite>,
    /// The class of each reload that has one.
    pub reload_classes: Vec<(ClassId, VReg)>,
    pub slot_params: BlockParamSlotMap,
    /// Values whose range ends at their last reference in the block defining them.
    pub shortened: Vec<VReg>,
}

impl SplitPlan {
    /// Whether the plan changes nothing, which is how the caller knows that
    /// splitting has converged.
    pub(crate) fn is_empty(&self) -> bool {
        self.insertions.iter().all(Vec::is_empty)
            && self.rewrites.is_empty()
            && self.reload_classes.is_empty()
            && self.slot_params.is_empty()
            && self.shortened.is_empty()
    }
}

/// A plan being made. Everything a split adds to the function goes through here.
pub(super) struct PlanBuilder<'a> {
    plan: SplitPlan,
    next_vreg: u32,
    slots: &'a mut SlotAllocator,
    /// Gets an entry for each VReg made here. A reload is as wide as the value it
    /// reads, and the allocator sizes a slot from this if it spills one again.
    vreg_types: &'a mut BTreeMap<VReg, Type>,
    /// The values this round takes out of the register file, so that no two rules
    /// move one value.
    victims: BTreeSet<VReg>,
}

impl<'a> PlanBuilder<'a> {
    pub(super) fn new(
        n_blocks: usize,
        next_vreg: u32,
        slots: &'a mut SlotAllocator,
        vreg_types: &'a mut BTreeMap<VReg, Type>,
    ) -> Self {
        PlanBuilder {
            plan: SplitPlan {
                insertions: vec![Vec::new(); n_blocks],
                ..Default::default()
            },
            next_vreg,
            slots,
            vreg_types,
            victims: BTreeSet::new(),
        }
    }

    /// One more than the highest VReg in use.
    pub(super) fn vreg_count(&self) -> usize {
        self.next_vreg as usize
    }

    pub(super) fn victims(&self) -> &BTreeSet<VReg> {
        &self.victims
    }

    /// Records that this round, or an earlier one, moved `vreg` to a slot.
    pub(super) fn claim(&mut self, vreg: VReg) {
        self.victims.insert(vreg);
    }

    fn fresh_vreg(&mut self) -> VReg {
        let vreg = VReg(self.next_vreg);
        self.next_vreg += 1;
        vreg
    }

    /// Reserves a slot wide enough for `vreg`.
    pub(super) fn slot_for(&mut self, vreg: VReg) -> i64 {
        let bytes = slot_bytes(vreg, self.vreg_types);
        self.slots.alloc_bytes(SlotOwner::Splitter, bytes) as i64
    }

    /// Stores `value` before instruction `at` of `block`.
    pub(super) fn store(&mut self, block: usize, at: usize, value: VReg, op: PseudoOp) {
        // Names the instruction and no value: a store has no result.
        let dst = self.fresh_vreg();
        let store = ScheduledInst {
            op: Op::Pseudo(op),
            dst,
            operands: vec![value],
            line: Line::NONE,
        };
        self.plan.insertions[block].push((at, store));
    }

    /// Produces `source` again with `op`, in a VReg of its own, before instruction
    /// `at` of `block`.
    pub(super) fn reload(
        &mut self,
        source: VReg,
        class: ValueClass,
        op: &Op,
        block: usize,
        at: usize,
    ) -> VReg {
        let dst = self.fresh_vreg();
        carry_vreg_type(self.vreg_types, source, dst);
        let reload = ScheduledInst {
            op: op.clone(),
            dst,
            operands: vec![],
            line: Line::NONE,
        };
        self.plan.insertions[block].push((at, reload));
        if let Some(class) = class {
            self.plan.reload_classes.push((class, dst));
        }
        dst
    }

    /// Makes the operand at `(block, instruction, operand)` read `to`.
    pub(super) fn rewrite(&mut self, (block, inst, operand): (usize, usize, usize), to: VReg) {
        self.plan.rewrites.push(OperandRewrite {
            block,
            inst,
            operand,
            to,
        });
    }

    /// Produces `source` again with `op` in `block`, once for each run of consecutive
    /// instructions of its `schedule` that read it.
    ///
    /// One reload over such a run holds a register exactly where a reload per use
    /// would. Over a gap it would hold one where nothing needs it, and the allocator
    /// could only spill it again. A call ends a run, since surviving it takes a
    /// callee-saved register.
    pub(super) fn reload_runs(
        &mut self,
        source: VReg,
        class: ValueClass,
        op: &Op,
        block: usize,
        schedule: &[ScheduledInst],
    ) {
        // A register is cheaper to fill again than to copy.
        let shared = !matches!(
            op,
            Op::Pure(PureOp::Iconst(..))
                | Op::Pseudo(PseudoOp::StackAddr(_) | PseudoOp::GlobalAddr(_))
        );
        let mut run: Option<(VReg, usize)> = None;
        for (inst, operand) in uses_of(schedule, source) {
            let reload = match run {
                Some((reload, last))
                    if shared && inst <= last + 1 && !schedule[last].op.is_call() =>
                {
                    reload
                }
                _ => self.reload(source, class, op, block, inst),
            };
            run = Some((reload, inst));
            self.rewrite((block, inst, operand), reload);
        }
    }

    pub(super) fn end_range_at_last_reference(&mut self, vreg: VReg) {
        self.plan.shortened.push(vreg);
    }

    pub(super) fn put_param_in_slot(
        &mut self,
        position: (BlockId, u32),
        info: SlotSpilledParamInfo,
    ) {
        self.plan.slot_params.insert(position, info);
    }

    pub(super) fn finish(self) -> SplitPlan {
        for (_, inst) in self.plan.insertions.iter().flatten() {
            match inst.op {
                Op::Pseudo(PseudoOp::SpillStore(_) | PseudoOp::XmmSpillStore(_)) => {
                    trace::fired("spill");
                }
                Op::Pseudo(_) => {}
                _ => trace::fired("remat"),
            }
        }
        if !self.plan.slot_params.is_empty() {
            trace::fired("param-in-slot");
        }
        self.plan
    }
}

/// Applies a plan to the schedules, and to the class map that says which VReg
/// holds a value where.
///
/// Afterwards `next_vreg` is above every VReg the plan made.
pub(in crate::compile) fn apply_plan_to(
    schedules: &mut [Vec<ScheduledInst>],
    class_to_vreg: &mut ClassVRegMap,
    next_vreg: &mut u32,
    plan: SplitPlan,
) {
    // Before the insertions, which move the instructions these name.
    for rewrite in &plan.rewrites {
        schedules[rewrite.block][rewrite.inst].operands[rewrite.operand] = rewrite.to;
    }
    for (schedule, insertions) in schedules.iter_mut().zip(plan.insertions) {
        insert_all(schedule, insertions);
    }

    // The final schedules say where each VReg lives. An index of the plan is out of
    // date once an insertion ahead of it has moved the block, and a lookup at the
    // old point would answer with the register the value had before its spill.
    let ranges = VRegRanges::of(schedules);
    for (class, vreg) in plan.reload_classes {
        let (start, end) = ranges.of_vreg(vreg);
        class_to_vreg.insert_segment(class, vreg, start, end);
    }
    // Past the entry, where `collect_alloc_block_params` looks a parameter up, so
    // that a parameter in a slot is given no register.
    for info in plan.slot_params.values() {
        let start = ProgramPoint::inst_point(info.block_idx, 1);
        class_to_vreg.truncate_segment_start(info.vreg, start);
    }
    for vreg in plan.shortened {
        let (_, end) = ranges.of_vreg(vreg);
        class_to_vreg.truncate_segment_end(vreg, end);
    }

    *next_vreg = (*next_vreg).max(first_unused_vreg(schedules));
}

/// Inserts each instruction before the index it is paired with, or at the end
/// where that is past it.
///
/// At one index the stores go first, and otherwise the last one added.
fn insert_all(schedule: &mut Vec<ScheduledInst>, mut insertions: Vec<(usize, ScheduledInst)>) {
    if insertions.is_empty() {
        return;
    }
    let is_load = |inst: &ScheduledInst| {
        matches!(
            inst.op,
            Op::Pseudo(PseudoOp::SpillLoad(_) | PseudoOp::XmmSpillLoad(_))
        )
    };
    insertions.sort_by_key(|(at, inst)| Reverse((*at, is_load(inst))));
    let mut merged = Vec::with_capacity(schedule.len() + insertions.len());
    for (idx, inst) in schedule.drain(..).enumerate() {
        while insertions.last().is_some_and(|&(at, _)| at <= idx) {
            merged.extend(insertions.pop().map(|(_, inst)| inst));
        }
        merged.push(inst);
    }
    merged.extend(insertions.into_iter().rev().map(|(_, inst)| inst));
    *schedule = merged;
}

/// Where each VReg is defined and last referenced in the block that defines it.
struct VRegRanges {
    /// The block, the definition's index, and the last reference's.
    entries: BTreeMap<VReg, (usize, usize, usize)>,
}

impl VRegRanges {
    fn of(schedules: &[Vec<ScheduledInst>]) -> Self {
        let mut entries: BTreeMap<VReg, (usize, usize, usize)> = BTreeMap::new();
        for (block, schedule) in schedules.iter().enumerate() {
            for (at, inst) in schedule.iter().enumerate() {
                entries.entry(inst.dst).or_insert((block, at, at));
            }
            // A use in another block reads a reload, which has a range of its own.
            for (at, inst) in schedule.iter().enumerate() {
                for operand in &inst.operands {
                    if let Some(entry) = entries.get_mut(operand)
                        && entry.0 == block
                    {
                        entry.2 = entry.2.max(at);
                    }
                }
            }
        }
        VRegRanges { entries }
    }

    /// From `vreg`'s definition to its last reference.
    ///
    /// Index 0 becomes 1, since point 0 is the block's entry. A reload at the top
    /// of a block then shares a point with the instruction reading it.
    fn of_vreg(&self, vreg: VReg) -> (ProgramPoint, ProgramPoint) {
        let &(block, def, last) = self
            .entries
            .get(&vreg)
            .unwrap_or_else(|| panic!("the split plan names {vreg:?}, which nothing defines"));
        (
            ProgramPoint::inst_point(block, def.max(1)),
            ProgramPoint::inst_point(block, last.max(1)),
        )
    }
}
