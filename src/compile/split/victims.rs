//! Relieving one overfull point: which values leave the register file, and how.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use crate::compile::program_point::ProgramPoint;
use crate::egraph::extract::{VReg, extract_at_with_memo};
use crate::ir::op::{ClassId, Op, PseudoOp};
use crate::ir::types::Type;
use crate::regalloc::VRegBitSet;
use crate::regalloc::spill::LOOP_DEPTH_PENALTY_BASE;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::reg::RegClass;

use super::liveness::live_before;
use super::plan::PlanBuilder;
use super::{Round, ValueClass, call_args, params};

/// What recomputing a value may cost before a slot is preferred. The cost model
/// prices the recomputation, times the loop-depth penalty.
const SLOT_STORE_LOAD_COST: f64 = 5.0;

/// Where a split takes effect.
#[derive(Clone, Copy, Debug)]
pub(super) enum SplitScope {
    /// The victim's uses in the block of the overshoot.
    InBlock,
    /// Every use, in every block.
    AcrossBlocks,
}

/// One point with more values than registers.
#[derive(Clone, Copy, Debug)]
pub(super) struct Overshoot {
    pub inst_idx: usize,
    pub class: RegClass,
    pub excess: u32,
    pub scope: SplitScope,
}

/// How a victim leaves the register file.
#[derive(Debug, Clone)]
pub(super) enum SplitKind {
    /// Emit this op again before each use.
    Remat(Op),
    /// Store after the definition and reload before each use.
    SlotSpill,
}

/// One block and the liveness its decisions read.
pub(super) struct BlockScan<'a> {
    pub idx: usize,
    pub schedule: &'a [ScheduledInst],
    /// What is live before each instruction, and at the exit.
    pub live: Vec<VRegBitSet>,
    pub call_args: BTreeSet<VReg>,
    def_at: BTreeMap<VReg, usize>,
    /// At how many points each VReg is live.
    range_lengths: BTreeMap<VReg, usize>,
}

impl<'a> BlockScan<'a> {
    pub(super) fn new(round: &Round<'a>, idx: usize) -> Self {
        let req = round.req;
        let schedule: &[ScheduledInst] = &req.schedules[idx];
        let live = live_before(schedule, &req.liveness.live_out[idx], req.arg_locs);
        // A range that starts at a point is as long as the points left, less those left
        // where it ends.
        let mut range_lengths: BTreeMap<VReg, usize> = BTreeMap::new();
        let nothing = VRegBitSet::default();
        for (at, here) in live.iter().enumerate() {
            let left = live.len() - at;
            let before = if at == 0 { &nothing } else { &live[at - 1] };
            for v in here.without(before) {
                *range_lengths.entry(v).or_insert(0) += left;
            }
            for v in before.without(here) {
                *range_lengths.get_mut(&v).expect("the range started") -= left;
            }
        }
        BlockScan {
            idx,
            schedule,
            live,
            call_args: call_args(schedule),
            def_at: schedule
                .iter()
                .enumerate()
                .map(|(at, inst)| (inst.dst, at))
                .collect(),
            range_lengths,
        }
    }

    fn point(&self, inst_idx: usize) -> ProgramPoint {
        if inst_idx == 0 {
            ProgramPoint::block_entry(self.idx)
        } else {
            ProgramPoint::inst_point(self.idx, inst_idx)
        }
    }
}

/// Why a value live at an overshoot cannot be the one to leave.
#[derive(Debug)]
enum Rejection {
    /// This round already moves it.
    AlreadyAVictim,
    /// Its definition does not precede the point.
    ///
    /// Both split shapes store the value after its definition, so neither changes
    /// what is live at a point before that. A block parameter is the case that
    /// matters: the edge's phi copies have written it before the first
    /// instruction, wherever its marker stands.
    DefinedLater,
    /// Spill traffic of an earlier round.
    SpillTraffic,
    /// A division's pair, which holds no register to store
    /// (`Op::result_in_fixed_regs`).
    FixedRegisters,
    /// The allocator leaves it in a slot where it does not fit, and could not leave a
    /// reload of it there.
    PassedOnStack,
    /// The instruction at the point reads it, so a reload of it is live there too.
    ReadHere,
    /// It lives in EFLAGS, or is the pair of a value and the flags, which only a projection
    /// takes apart.
    NotARegister,
}

fn rejection(
    round: &Round,
    scan: &BlockScan,
    inst_idx: usize,
    victims: &VRegBitSet,
    vreg: VReg,
) -> Option<Rejection> {
    if victims.contains(vreg) {
        return Some(Rejection::AlreadyAVictim);
    }
    if round.req.stack_args.contains(vreg) {
        return Some(Rejection::PassedOnStack);
    }
    if let Some(inst) = scan.schedule.get(inst_idx)
        && inst.operands.contains(&vreg)
        && !scan.live[inst_idx + 1].contains(vreg)
    {
        return Some(Rejection::ReadHere);
    }
    // A value with no definition here flows through the block. A split across
    // blocks stores it where it is defined.
    let &def_at = scan.def_at.get(&vreg)?;
    if def_at >= inst_idx {
        return Some(Rejection::DefinedLater);
    }
    let op = &scan.schedule[def_at].op;
    if op.spill_slot().is_some() {
        return Some(Rejection::SpillTraffic);
    }
    if op.result_in_fixed_regs() {
        return Some(Rejection::FixedRegisters);
    }
    // The e-graph knows a value's type where the op alone does not, as for the
    // `Proj1` of an ALU pair.
    let egraph = round.req.egraph;
    let class = round
        .req
        .class_to_vreg
        .vreg_to_class(vreg, scan.point(inst_idx))?;
    let ty = &egraph.class(egraph.find_immutable(class)).ty;
    matches!(ty, Type::Flags | Type::Pair(..)).then_some(Rejection::NotARegister)
}

/// Plans the splits that bring one point back within its budget, and returns the values
/// they move.
///
/// Plans nothing where every value live there is rejected, and the point then
/// reaches the allocator as it is.
pub(super) fn relieve(
    round: &Round,
    scan: &BlockScan,
    overshoot: Overshoot,
    plan: &mut PlanBuilder,
) -> Vec<VReg> {
    let (name, block_idx) = (&round.req.func.name, scan.idx);
    let Overshoot {
        inst_idx, excess, ..
    } = overshoot;
    let live = &scan.live[inst_idx];
    let in_class = || {
        live.iter()
            .filter(|&v| round.is_of_class(v, overshoot.class))
    };
    let reject = |v| rejection(round, scan, inst_idx, plan.victims(), v);

    let mut candidates: Vec<VReg> = in_class().filter(|&v| reject(v).is_none()).collect();
    if round.traced() {
        if candidates.is_empty() {
            let why: Vec<String> = in_class()
                .map(|v| format!("{v:?} ({:?})", reject(v)))
                .collect();
            tracing::debug!(
                target: "blitz::split",
                "[{name}] block {block_idx}: STALLED at {overshoot:?}, no eligible victim among {}",
                why.join(", "),
            );
        } else {
            tracing::debug!(target: "blitz::split", "[{name}] block {block_idx}: {overshoot:?}");
        }
    }
    let offered = candidates.len();
    // A long range relieves more points, and a spill in a loop costs an access
    // every iteration.
    let relief = |v: &VReg| {
        let length = scan.range_lengths.get(v).copied().unwrap_or(0) as u64;
        Reverse(length / depth_penalty(round.loop_depth(*v)))
    };
    match overshoot.scope {
        SplitScope::InBlock => candidates.sort_by_key(relief),
        // The value leaves at every use in the function. Its range in this block says nothing
        // about those, and a value defined ahead of a loop may be read all over it.
        SplitScope::AcrossBlocks => {
            candidates.sort_by_key(|v| (round.uses(*v).cost_to_move(), relief(v)));
        }
    }
    candidates.truncate(excess as usize);
    let victims = candidates;
    if round.traced() && !victims.is_empty() {
        tracing::debug!(
            target: "blitz::split",
            "[{name}] block {block_idx} at [{inst_idx}]: victims={victims:?} of {offered} candidates",
        );
    }

    let class_at_point = |v| {
        round
            .req
            .class_to_vreg
            .vreg_to_class(v, scan.point(inst_idx))
    };
    let live_classes: BTreeSet<ClassId> = live.iter().filter_map(class_at_point).collect();
    for &victim in &victims {
        plan.claim(victim);
        // A split in the block rewrites the victim's uses there, so it needs a
        // definition and a use to work with. A value read in a later block would keep its
        // register up to the end of this one all the same.
        let local = scan.def_at.contains_key(&victim)
            && round.uses(victim).in_block(scan.idx).next().is_some()
            && !scan.live[scan.schedule.len()].contains(victim);
        match overshoot.scope {
            SplitScope::InBlock if local => {
                let kind = choose_split_kind(
                    round,
                    victim,
                    class_at_point(victim),
                    &scan.call_args,
                    &live_classes,
                );
                split_in_block(round, scan, victim, overshoot.class, kind, plan);
            }
            _ => split_across_blocks(round, victim, overshoot.class, plan),
        }
    }
    victims
}

fn depth_penalty(loop_depth: u32) -> u64 {
    LOOP_DEPTH_PENALTY_BASE.saturating_pow(loop_depth).max(1)
}

/// Decides whether `victim` is recomputed at its uses or kept in a slot.
///
/// A call argument is never recomputed: the call finds it in the VReg it names.
///
/// Cheap is not the same as recomputable. `BlockParam`, `Param`, `CallResult` and
/// `LoadResult` are leaves that cost nothing because their value is already in a
/// register at one point, and emitting one again names a register nothing writes.
pub(super) fn choose_split_kind(
    round: &Round,
    victim: VReg,
    class: ValueClass,
    call_args: &BTreeSet<VReg>,
    live_classes: &BTreeSet<ClassId>,
) -> SplitKind {
    let req = round.req;
    if call_args.contains(&victim) {
        return SplitKind::SlotSpill;
    }
    let cheapest = class.and_then(|class| {
        extract_at_with_memo(
            req.egraph,
            class,
            live_classes,
            req.cost_model,
            &req.extraction.choices,
        )
    });
    match cheapest {
        Some(node)
            if node.op.is_rematerializable()
                && node.cost * depth_penalty(round.loop_depth(victim)) as f64
                    <= SLOT_STORE_LOAD_COST =>
        {
            SplitKind::Remat(node.op)
        }
        _ => SplitKind::SlotSpill,
    }
}

/// Splits `victim` at its uses in the block that defines it.
pub(super) fn split_in_block(
    round: &Round,
    scan: &BlockScan,
    victim: VReg,
    reg_class: RegClass,
    kind: SplitKind,
    plan: &mut PlanBuilder,
) {
    let class = class_at_entry(round, victim, scan.idx);
    let reload = match kind {
        SplitKind::Remat(op) => op,
        SplitKind::SlotSpill => {
            let slot = plan.slot_for(victim);
            let store_at = after_def(scan.schedule, scan.def_at[&victim]);
            let store = PseudoOp::spill_store(slot, reg_class);
            plan.store(scan.idx, store_at, victim, store);
            Op::Pseudo(PseudoOp::spill_load(slot, reg_class))
        }
    };
    let uses = round.uses(victim);
    plan.reload_runs(victim, class, &reload, (scan.idx, scan.schedule), uses);
}

/// Splits `victim` at its uses in every block, the terminators' among them.
///
/// A block parameter gets the slot itself, which each predecessor fills. Stored behind its
/// marker instead, it would need a register on every edge, and one that arrives from the
/// same slot would be loaded for the jump and stored back.
///
/// Storing any other value ends its live range at the store. A value that recomputes from
/// nothing is emitted again at each use instead, which costs no more than the
/// reload and needs neither store nor slot.
pub(super) fn split_across_blocks(
    round: &Round,
    victim: VReg,
    reg_class: RegClass,
    plan: &mut PlanBuilder,
) {
    if params::fits_a_slot(round, victim) {
        let slot = plan.slot_for(victim);
        params::move_to_slot(round, victim, slot, plan);
        return;
    }
    let schedules = round.req.schedules;
    let uses = round.uses(victim);
    let (def_block, def_at) = uses.first_def.unwrap_or_else(|| {
        panic!(
            "'{}': {victim:?} is live and no instruction defines it, so there is nowhere \
             to store it",
            round.req.func.name
        )
    });
    let class = class_at_entry(round, victim, def_block);

    let def = &schedules[def_block][def_at].op;
    let recomputed = def.is_rematerializable() && uses.recomputable;
    let reload = if recomputed {
        def.clone()
    } else {
        let slot = plan.slot_for(victim);
        let store_at = after_def(&schedules[def_block], def_at);
        let store = PseudoOp::spill_store(slot, reg_class);
        plan.store(def_block, store_at, victim, store);
        Op::Pseudo(PseudoOp::spill_load(slot, reg_class))
    };
    if class.is_some() {
        plan.end_range_at_last_reference(victim);
    }
    for &block in &uses.blocks {
        plan.reload_runs(victim, class, &reload, (block, &schedules[block]), uses);
    }
}

fn class_at_entry(round: &Round, vreg: VReg, block_idx: usize) -> ValueClass {
    round
        .req
        .class_to_vreg
        .vreg_to_class(vreg, ProgramPoint::block_entry(block_idx))
}

/// The first position after a definition where a store may go.
///
/// A projection takes its value out of a register its producer still owns, so
/// nothing may come between the two.
fn after_def(schedule: &[ScheduledInst], def_at: usize) -> usize {
    let projections = schedule[def_at + 1..]
        .iter()
        .take_while(|inst| inst.op.is_projection())
        .count();
    def_at + 1 + projections
}
