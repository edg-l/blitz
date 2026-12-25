//! What is live at each instruction of a block, and the register pressure it
//! makes.

use std::collections::BTreeSet;

use crate::egraph::extract::VReg;
use crate::ir::op::Op;
use crate::regalloc::VRegBitSet;
use crate::regalloc::interference::VRegSet;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{ArgLoc, marker_is_entry_resident};

use super::victims::BlockScan;
use super::{ClassBudget, Overshoot, SplitScope};

/// The parameters that hold a register from before the first instruction, and the
/// end of the run of markers they hold it over.
///
/// The scheduler puts a marker wherever the dependence order allows, so a backward
/// scan reads almost nothing as live across the run, at exactly the point where a
/// whole parallel copy or argument list is resident. A stack-passed parameter is
/// not among them: its marker is the load.
///
/// `add_param_interferences` tells the colouring the same thing, and the two must
/// agree.
fn entry_residents(schedule: &[ScheduledInst], arg_locs: &[ArgLoc]) -> (usize, VRegBitSet) {
    let end = schedule
        .iter()
        .rposition(|inst| inst.op.is_param_marker())
        .map_or(0, |last| last + 1);
    let params = schedule[..end]
        .iter()
        .filter(|inst| marker_is_entry_resident(&inst.op, arg_locs))
        .map(|inst| inst.dst)
        .collect();
    (end, params)
}

/// The VRegs live before each instruction. The last entry is what is live at the
/// block's exit.
///
/// `live_out` seeds the scan, so a value read only in a later block is live here
/// from its definition on.
pub(super) fn live_before(
    schedule: &[ScheduledInst],
    live_out: &VRegSet,
    arg_locs: &[ArgLoc],
) -> Vec<VRegBitSet> {
    let mut result = vec![VRegBitSet::default(); schedule.len() + 1];
    let mut live = VRegBitSet::default();
    live.extend(live_out.iter().map(|v| VReg(v as u32)));
    result[schedule.len()] = live.clone();
    for (i, inst) in schedule.iter().enumerate().rev() {
        live.remove(inst.dst);
        live.extend(inst.operands.iter().copied());
        result[i] = live.clone();
    }

    let (end, params) = entry_residents(schedule, arg_locs);
    for live in &mut result[..end] {
        live.union_with(&params);
    }
    result
}

/// The pressure of each class at every point of a block, without keeping what is
/// live there.
///
/// Counts what [`pressure_of`] does with `evicted`. A live set is as wide
/// as the function's highest live VReg, and most blocks have no overfull point to
/// read one at.
pub(super) fn pressures_only(
    schedule: &[ScheduledInst],
    live_out: &VRegSet,
    classes: [&ClassBudget; 2],
    evicted: &VRegBitSet,
    arg_locs: &[ArgLoc],
) -> [Vec<u32>; 2] {
    let (end, params) = entry_residents(schedule, arg_locs);
    let mut live = VRegBitSet::default();
    live.extend(live_out.iter().map(|v| VReg(v as u32)));

    // A point in the run of markers holds every resident parameter, and whatever
    // else is live.
    let params_in_class = classes.map(|class| -> VRegBitSet {
        let in_class = |v: &VReg| class.members.contains(*v);
        params.iter().filter(in_class).collect()
    });
    let evicted_in_class = classes.map(|class| -> VRegBitSet {
        let in_class = |v: &VReg| class.members.contains(*v);
        evicted.iter().filter(in_class).collect()
    });
    let mut out = classes.map(|_| vec![0; schedule.len() + 1]);
    let mut record = |i: usize, live: &VRegBitSet| {
        for (c, class) in classes.iter().enumerate() {
            let mut count = live.count_in(&class.members);
            if i < end {
                count += params_in_class[c].len() - live.count_in(&params_in_class[c]);
            }
            let counted = |v: VReg| live.contains(v) || (i < end && params.contains(v));
            if !evicted_in_class[c].is_empty() {
                let read_here = schedule.get(i).map_or(&[][..], |inst| &inst.operands);
                let read: BTreeSet<VReg> = read_here.iter().copied().collect();
                let in_register =
                    |v: &&VReg| live.contains(**v) && evicted_in_class[c].contains(**v);
                count -= live.count_in(&evicted_in_class[c]);
                count += read.iter().filter(in_register).count() as u32;
            }
            if defines_uncounted(schedule.get(i), class, counted) {
                count += 1;
            }
            out[c][i] = count;
        }
    };
    record(schedule.len(), &live);
    for (i, inst) in schedule.iter().enumerate().rev() {
        live.remove(inst.dst);
        live.extend(inst.operands.iter().copied());
        record(i, &live);
    }
    out
}

/// The pressure of one class at every point of a block.
///
/// A value in `evicted` counts only where the instruction reads it: the plan
/// leaves it in its slot elsewhere. The live sets predate the plan, so counting it
/// would make every later block evict its own values to pay for an excess the plan
/// has already removed. Where the plan leaves a reload live across a point this
/// undercounts, and the next round measures the schedule the plan produced.
pub(super) fn pressure_of(
    class: &ClassBudget,
    scan: &BlockScan,
    evicted: &BTreeSet<VReg>,
) -> Vec<u32> {
    scan.live
        .iter()
        .enumerate()
        .map(|(i, live)| {
            let inst = scan.schedule.get(i);
            let read_here = inst.map_or(&[][..], |inst| &inst.operands);
            let in_slot = |v: &&VReg| {
                live.contains(**v) && class.members.contains(**v) && !read_here.contains(v)
            };
            let held =
                live.count_in(&class.members) - evicted.iter().filter(in_slot).count() as u32;
            held + u32::from(defines_uncounted(inst, class, |v| live.contains(v)))
        })
        .collect()
}

/// Whether `inst` defines a value of `class` that `counted` does not hold yet.
///
/// The interference graph makes a definition interfere with everything live before
/// it, so the clique at an instruction is one more than the live count.
fn defines_uncounted(
    inst: Option<&ScheduledInst>,
    class: &ClassBudget,
    counted: impl Fn(VReg) -> bool,
) -> bool {
    inst.is_some_and(|inst| {
        !inst.op.has_no_result() && class.members.contains(inst.dst) && !counted(inst.dst)
    })
}

/// Which values a point is judged by.
#[derive(Clone, Copy)]
pub(super) enum Count {
    /// Those live before the instruction that need a register, each one of its own. A call
    /// argument passed on the stack may sit in a slot.
    Live,
    /// All that are live, and the instruction's result, which may take the register of an
    /// operand.
    WithResult,
}

/// The overfull points of one class in a block, from its start on.
pub(super) struct Sweep<'a> {
    class: &'a ClassBudget,
    /// The values live before each instruction, and its result.
    pressure: Vec<u32>,
    /// How many of those at each point may do without a register.
    unsure: Vec<u32>,
    /// The first point not looked at yet.
    from: usize,
}

impl<'a> Sweep<'a> {
    pub(super) fn new(
        class: &'a ClassBudget,
        scan: &BlockScan,
        evicted: &BTreeSet<VReg>,
        stack_args: &VRegBitSet,
    ) -> Self {
        let unsure = |(i, live): (usize, &VRegBitSet)| {
            let inst = scan.schedule.get(i);
            let read_here = inst.map_or(&[][..], |inst| &inst.operands);
            let counted = |v: &VReg| {
                live.contains(*v)
                    && class.members.contains(*v)
                    && (!evicted.contains(v) || read_here.contains(v))
            };
            let result = defines_uncounted(inst, class, |v| live.contains(v));
            stack_args.iter().filter(counted).count() as u32 + u32::from(result)
        };
        Sweep {
            class,
            pressure: pressure_of(class, scan, evicted),
            unsure: scan.live.iter().enumerate().map(unsure).collect(),
            from: 0,
        }
    }

    /// The next point where `count` is more than the class has registers.
    pub(super) fn next(&mut self, count: Count) -> Option<Overshoot> {
        let counted = |i: usize| match count {
            Count::Live => self.pressure[i] - self.unsure[i],
            Count::WithResult => self.pressure[i],
        };
        let over = |&i: &usize| counted(i) > self.class.budget;
        let end = self.pressure.len();
        let at = (self.from..end).find(over);
        let excess = at.map(|at| counted(at) - self.class.budget);
        self.from = at.unwrap_or(end);
        Some(Overshoot {
            inst_idx: at?,
            class: self.class.class,
            excess: excess?,
            scope: SplitScope::InBlock,
        })
    }

    /// Goes back to the start of the block.
    pub(super) fn restart(&mut self) {
        self.from = 0;
    }

    /// Goes past `overshoot`, for which the plan evicted `victims`.
    pub(super) fn pass(&mut self, scan: &BlockScan, overshoot: Overshoot, victims: &[VReg]) {
        self.from = overshoot.inst_idx + 1;
        for (i, live) in scan.live.iter().enumerate().skip(self.from) {
            // As `pressure_of` counts one.
            let read_here = scan.schedule.get(i).map_or(&[][..], |inst| &inst.operands);
            let gone = |v: &&VReg| live.contains(**v) && !read_here.contains(v);
            self.pressure[i] -= victims.iter().filter(gone).count() as u32;
        }
    }
}

/// The worst overshoot at an instruction that takes registers away.
///
/// `left_at` says how many registers of the class a value live across such an
/// instruction can sit in, and nothing for any other instruction.
///
/// A call argument that dies at the call is not counted. It must be in its ABI
/// register there, so no spill can help. `add_clobber_interferences` excludes the
/// same ones. Nor is a value in `evicted`, which the plan keeps in its slot across it: one
/// live across every call of a function would otherwise be made up for at each of them.
pub(super) fn call_crossing_overshoot(
    class: &ClassBudget,
    scan: &BlockScan,
    evicted: &BTreeSet<VReg>,
    left_at: impl Fn(&Op) -> Option<u32>,
) -> Option<Overshoot> {
    let mut worst: Option<Overshoot> = None;
    for (inst_idx, inst) in scan.schedule.iter().enumerate() {
        let Some(left) = left_at(&inst.op) else {
            continue;
        };
        let live_after = &scan.live[inst_idx + 1];
        let crossing = scan.live[inst_idx]
            .iter()
            .filter(|&v| class.members.contains(v) && !evicted.contains(&v))
            .filter(|&v| !scan.call_args.contains(&v) || live_after.contains(v))
            .count() as u32;
        let excess = crossing.saturating_sub(left);
        if excess > worst.map_or(0, |w| w.excess) {
            worst = Some(Overshoot {
                inst_idx,
                class: class.class,
                excess,
                scope: SplitScope::AcrossBlocks,
            });
        }
    }
    worst
}
