use std::collections::{BTreeMap, BTreeSet};

use smallvec::{SmallVec, smallvec};

use crate::egraph::EGraph;
use crate::egraph::extract::{ClassVRegMap, VReg};
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::BasicBlock;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::regalloc::interference::VRegSet;
use crate::regalloc::interference::division_results;
use crate::schedule::scheduler::ScheduledInst;

use super::flags_remat::writes_flags;
use super::late_reads::LateReads;

/// If the block terminator is a Branch, mark its `cond` VReg as consumed after
/// all non-terminator barriers. This ensures the flags-setting instruction
/// (e.g. X86Sub) is scheduled in the last barrier group, after all calls that
/// would clobber EFLAGS.
pub(super) fn mark_branch_cond_barrier(
    terminator: Option<&EffectfulOp>,
    non_term_count: usize,
    vreg_to_arg: &mut BTreeMap<VReg, usize>,
) {
    if let Some(EffectfulOp::Branch { cond, .. }) = terminator
        && let Some(vreg) = cond.vreg()
    {
        // Force the cond VReg into the group after all effectful ops.
        // Use max (not min like mark_arg) because we need this to come
        // AFTER all calls, overriding any earlier constraint.
        let entry = vreg_to_arg.entry(vreg).or_insert(non_term_count);
        *entry = (*entry).max(non_term_count);
    }
}

/// Build barrier maps and mark the branch condition in one step.
///
/// Combines `build_barrier_maps` + `mark_branch_cond_barrier` which are always
/// called together.
pub(super) fn build_barrier_context(
    block: &BasicBlock,
    egraph: &EGraph,
    class_to_vreg: &ClassVRegMap,
    schedule: &[ScheduledInst],
) -> (BTreeMap<VReg, usize>, BTreeMap<VReg, usize>) {
    let non_term_count = block.non_term_count();
    let non_term_ops = &block.ops[..non_term_count];
    let (result_map, mut arg_map) =
        build_barrier_maps(non_term_ops, egraph, class_to_vreg, schedule);
    mark_branch_cond_barrier(block.ops.last(), non_term_count, &mut arg_map);
    (result_map, arg_map)
}

/// Build barrier maps: which VRegs are produced/consumed by each effectful op.
///
/// Every VReg *this block's schedule defines* for an argument's class is
/// constrained, rather than the one a point lookup answers with. The point is
/// the thing that cannot be asked for here: resolving a class to a VReg needs a
/// program point, the point depends on the instruction order, and the order is
/// what this map exists to constrain. Asking at block entry answered with the
/// VReg some earlier block emitted, so a class the block re-emitted carried no
/// constraint at all -- the scheduler was free to place its definition after the
/// call that reads it, and the emitted code passed whatever the register held on
/// entry. A class with more than one copy in a block gets all of them
/// constrained, which is what the copies being the same value permits.
pub(super) fn build_barrier_maps(
    non_term_ops: &[EffectfulOp],
    egraph: &EGraph,
    class_to_vreg: &ClassVRegMap,
    schedule: &[ScheduledInst],
) -> (BTreeMap<VReg, usize>, BTreeMap<VReg, usize>) {
    let mut vreg_to_result: BTreeMap<VReg, usize> = BTreeMap::new();
    let mut vreg_to_arg: BTreeMap<VReg, usize> = BTreeMap::new();

    // Which class each of this block's VRegs carries. A VReg belongs to one
    // class, so the direction inverts without an ambiguity to resolve.
    let defined: BTreeSet<VReg> = schedule.iter().map(|inst| inst.dst).collect();
    let mut vreg_class: BTreeMap<VReg, ClassId> = BTreeMap::new();
    for (class, vreg) in class_to_vreg.iter() {
        if defined.contains(&vreg) {
            vreg_class.insert(vreg, egraph.unionfind.find_immutable(class));
        }
    }
    let mut class_vregs: BTreeMap<ClassId, Vec<VReg>> = BTreeMap::new();
    for (&vreg, &class) in &vreg_class {
        class_vregs.entry(class).or_default().push(vreg);
    }

    // Mark every VReg of a ClassId as consumed by barrier_k (earliest wins).
    let mark = |target: &mut BTreeMap<VReg, usize>, cid: ClassId, barrier_k: usize| {
        let canon = egraph.unionfind.find_immutable(cid);
        for &vreg in class_vregs.get(&canon).into_iter().flatten() {
            let entry = target.entry(vreg).or_insert(barrier_k);
            *entry = (*entry).min(barrier_k);
        }
    };
    // A folded address has no VReg of its own: the access reads its components,
    // which are what must be computed before it.
    let mark_address = |target: &mut BTreeMap<VReg, usize>, addr: &EffOperand, barrier_k: usize| {
        let EffOperand::Folded(f) = addr else {
            mark(target, addr.class(), barrier_k);
            return;
        };
        for vreg in f.role_vregs() {
            if defined.contains(&vreg) {
                let entry = target.entry(vreg).or_insert(barrier_k);
                *entry = (*entry).min(barrier_k);
            }
        }
    };
    for (barrier_k, op) in non_term_ops.iter().enumerate() {
        match op {
            EffectfulOp::Load { addr, result, .. } => {
                mark(&mut vreg_to_result, result.class(), barrier_k);
                mark_address(&mut vreg_to_arg, addr, barrier_k);
            }
            EffectfulOp::Store { addr, val, .. } => {
                mark_address(&mut vreg_to_arg, addr, barrier_k);
                mark(&mut vreg_to_arg, val.class(), barrier_k);
            }
            EffectfulOp::Sync { args, result, .. } => {
                if let Some(result) = result {
                    mark(&mut vreg_to_result, result.class(), barrier_k);
                }
                for arg in args {
                    mark(&mut vreg_to_arg, arg.class(), barrier_k);
                }
            }
            EffectfulOp::Call { args, results, .. } => {
                for &result_cid in results {
                    mark(&mut vreg_to_result, result_cid.class(), barrier_k);
                }
                for arg in args {
                    mark(&mut vreg_to_arg, arg.class(), barrier_k);
                }
            }
            _ => {}
        }
    }
    (vreg_to_result, vreg_to_arg)
}

/// Bring the groups a block was sorted by up to date with what has moved or been
/// inserted since: parameters hoisted to the front, and comparisons re-emitted.
///
/// An instruction with no group takes that of the one before it. Deriving the
/// groups again from the operands would answer for a different order, and a store
/// placed by that answer can pass a load it has to precede.
pub(super) fn group_by_position(sched: &[ScheduledInst], vreg_group: &mut BTreeMap<VReg, usize>) {
    let mut current = 0;
    for inst in sched {
        if matches!(
            inst.op,
            Op::Pure(PureOp::Param(..)) | Op::Pure(PureOp::BlockParam(..))
        ) {
            vreg_group.insert(inst.dst, 0);
            continue;
        }
        let group = *vreg_group.entry(inst.dst).or_insert(current);
        debug_assert!(
            group >= current,
            "{:?} is in barrier group {group}, after an instruction in group {current}",
            inst.dst
        );
        current = group;
    }
}

/// Move each value only the terminator reads to the group of the last reader of
/// its operands.
///
/// `i + 1` on a loop's back edge is the shape. Computed before the load that
/// still reads `i`, it is live at once with `i`, the two cannot share a register,
/// and the edge copies one to the other every iteration.
///
/// The group chosen is the earliest at which some operand has had its last
/// read, so no operand is live into a later group than it was. The order inside a
/// group is `ScheduleDag::read_before_overwritten`'s.
pub(super) fn sink_terminator_values(
    sched: &[ScheduledInst],
    non_term_ops: &[EffectfulOp],
    vreg_to_result: &BTreeMap<VReg, usize>,
    vreg_to_arg: &BTreeMap<VReg, usize>,
    branch_cond: Option<VReg>,
    vreg_group: &mut BTreeMap<VReg, usize>,
) {
    let insts = sched.iter().map(|i| (&i.op, i.dst, i.operands.clone()));
    let reads = LateReads::of(insts, non_term_ops);
    let by_dst: BTreeMap<VReg, &ScheduledInst> = sched.iter().map(|i| (i.dst, i)).collect();
    for root in sched {
        let v = root.dst;
        if !reads.insts(v).is_empty()
            || reads.last_barrier(v).is_some()
            || vreg_to_result.contains_key(&v)
            || vreg_to_arg.contains_key(&v)
            || branch_cond == Some(v)
        {
            continue;
        }
        // The value half of a pair moves with the instruction that writes it. A
        // pair whose flags are read too stays where they need it.
        let computed_by = match (&root.op, &root.operands[..]) {
            (Op::Pure(PureOp::Proj0), &[pair]) if reads.insts(pair).len() == 1 => by_dst.get(&pair),
            (Op::Mach(_) | Op::Pure(PureOp::Addr { .. }), _) => Some(&root),
            _ => None,
        };
        let Some(inst) = computed_by else { continue };
        if !matches!(inst.op, Op::Mach(_) | Op::Pure(PureOp::Addr { .. })) || inst.op.is_division()
        {
            continue;
        }
        let last_read = |operand: &VReg| {
            let by_inst = reads
                .insts(*operand)
                .iter()
                .filter(|&&reader| reader != inst.dst)
                .filter_map(|reader| vreg_group.get(reader).copied())
                .max();
            let by_barrier = reads.last_barrier(*operand).map(|k| k + 1);
            by_inst.max(by_barrier)
        };
        let Some(Some(group)) = inst.operands.iter().map(last_read).min() else {
            continue;
        };
        if group <= vreg_group[&v] {
            continue;
        }
        crate::trace::fired("sink-update");
        for moved in [v, inst.dst] {
            vreg_group.insert(moved, group);
        }
    }
}

/// The group after the last call of `effectful`, or the first group without one.
fn group_after_calls(effectful: &[EffectfulOp]) -> usize {
    let last = effectful
        .iter()
        .rposition(|op| matches!(op, EffectfulOp::Call { .. }));
    last.map_or(0, |call| call + 1)
}

/// Assign each scheduled instruction to a barrier group and return the group mapping.
///
/// `effectful` is the block's effectful ops without the terminator. A value nothing in the
/// block reads goes after its last call: computed before, it would have to be kept from the
/// registers the call overwrites. It stays before the call where more than one operand would
/// have to be kept instead. One that needs no register to compute goes last.
///
/// `overwritten` pairs each parameter an edge out of the block writes with the value written.
/// Such a parameter is read by nothing after that value is computed.
pub(super) fn assign_barrier_groups(
    sched: &[ScheduledInst],
    vreg_to_result_of_barrier: &BTreeMap<VReg, usize>,
    vreg_to_arg_of_barrier: &BTreeMap<VReg, usize>,
    effectful: &[EffectfulOp],
    overwritten: &[(VReg, VReg)],
) -> BTreeMap<VReg, usize> {
    // Propagate barrier arg constraints to transitive operands.
    // If v3 must be ready at barrier 0, then v3's operands must also be at
    // barrier 0 or earlier. Without this, an operand with a later barrier
    // constraint (e.g. v0 at barrier 4) would pull v3 to group 4 via the
    // forward pass's max(operand_groups, barrier_constraint).
    let mut vreg_to_arg = vreg_to_arg_of_barrier.clone();
    let mut changed = true;
    while changed {
        changed = false;
        for inst in sched {
            if let Some(&barrier_k) = vreg_to_arg.get(&inst.dst) {
                for &op in &inst.operands {
                    // Inserting a constraint counts as a change. Without this
                    // the fixpoint can stop one level short: an operand that
                    // gains its first constraint here never gets the chance to
                    // pass it on, so a value further up the chain keeps a
                    // later barrier's constraint and is emitted after the
                    // barrier that actually needs it.
                    match vreg_to_arg.entry(op) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(barrier_k);
                            changed = true;
                        }
                        std::collections::btree_map::Entry::Occupied(mut slot) => {
                            if barrier_k < *slot.get() {
                                slot.insert(barrier_k);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }
    let vreg_to_arg_of_barrier = &vreg_to_arg;

    // A division leaves its quotient in RAX and its remainder in RDX, and nothing
    // models that implicit liveness: the projection that moves a result into a
    // VReg is the only thing that reads those registers, and no interference edge
    // says so. So a projection has to run in the division's own group. What
    // separates two groups is a barrier, a call is a barrier, and a call destroys
    // both registers -- a quotient consumed after the next call read whatever that
    // call left in RAX.
    let div_dsts = division_results(sched);
    let div_proj_source = |inst: &ScheduledInst| -> Option<VReg> {
        if !matches!(inst.op, Op::Pure(PureOp::Proj0) | Op::Pure(PureOp::Proj1)) {
            return None;
        }
        inst.operands
            .first()
            .copied()
            .filter(|v| div_dsts.contains(v))
    };

    let mut vreg_group: BTreeMap<VReg, usize> = BTreeMap::new();
    for inst in sched {
        let mut min_group: usize = 0;
        for &operand_vreg in &inst.operands {
            if let Some(&barrier_k) = vreg_to_result_of_barrier.get(&operand_vreg) {
                min_group = min_group.max(barrier_k + 1);
            }
            if let Some(&og) = vreg_group.get(&operand_vreg) {
                min_group = min_group.max(og);
            }
        }
        // Barrier results (LoadResult, CallResult) are anchored to the group
        // right after their producing barrier. They must NOT be pushed later by
        // vreg_to_arg (which reflects consuming barriers); their operands
        // (populated by populate_effectful_operands) keep them alive.
        if let Some(&barrier_k) = vreg_to_result_of_barrier.get(&inst.dst) {
            min_group = min_group.max(barrier_k + 1);
        } else if let Some(&arg_barrier_k) = vreg_to_arg_of_barrier.get(&inst.dst) {
            min_group = min_group.max(arg_barrier_k);
        }
        // Pinned, not merely bounded below: a consuming barrier's constraint would
        // otherwise push the projection past the call that clobbers the register it
        // reads.
        if let Some(src) = div_proj_source(inst)
            && let Some(&div_group) = vreg_group.get(&src)
        {
            min_group = div_group;
        }
        vreg_group.insert(inst.dst, min_group);
    }
    // Backward propagation: pull definitions closer to their consumers to
    // reduce register pressure. A value in group 0 consumed only in group 3
    // can move to group 3, keeping its register live for less time.
    //
    // Build consumers map: for each VReg, which scheduled instructions use it.
    let mut consumers: BTreeMap<VReg, Vec<VReg>> = BTreeMap::new();
    for inst in sched {
        for &op in &inst.operands {
            consumers.entry(op).or_default().push(inst.dst);
        }
    }
    let defined: BTreeSet<VReg> = sched.iter().map(|inst| inst.dst).collect();
    let after_calls = group_after_calls(effectful);
    let mut changed = true;
    while changed {
        changed = false;
        for inst in sched.iter().rev() {
            let v = inst.dst;

            // Moving `v` later frees one register and holds one for each operand that
            // nothing else reads that late. A running total is where the two differ:
            // each step would follow the next one below the last load, and every
            // loaded value would wait there with it. A value from outside the block
            // is not counted, since it may be live across the block anyway. An
            // instruction with a flags half stays with whatever reads the flags.
            let read_until = |operand: &VReg, reader: VReg| {
                let read_by = consumers[operand].iter().filter(|&&c| c != reader);
                let by_inst = read_by.filter_map(|c| vreg_group.get(c).copied()).max();
                by_inst.max(vreg_to_arg_of_barrier.get(operand).copied())
            };
            let outlives_its_operands = |inst: &ScheduledInst, target: usize| {
                let operands: BTreeSet<VReg> = inst.operands.iter().copied().collect();
                !writes_flags(&inst.op)
                    && operands
                        .iter()
                        .filter(|o| defined.contains(o) && read_until(o, inst.dst) < Some(target))
                        .count()
                        > 1
            };

            // Skip barrier results (LoadResult, CallResult): they are anchored
            // to the group right after their producing barrier. Moving them later
            // would let the regalloc reuse their register before consumers read it.
            if vreg_to_result_of_barrier.contains_key(&v) {
                continue;
            }

            // Division projections are anchored to their division for the same
            // reason: the register they read is not theirs to keep.
            if div_proj_source(inst).is_some() {
                continue;
            }

            let current = *vreg_group.get(&v).unwrap_or(&0);

            // Compute latest valid group: minimum of all consumers' groups.
            let max_from_consumers = consumers
                .get(&v)
                .and_then(|cs| cs.iter().filter_map(|c| vreg_group.get(c)).min().copied());

            // Without a consumer here, only barriers, the terminator or later blocks
            // read it.
            let latest = max_from_consumers.unwrap_or_else(|| {
                if inst.op.is_rematerializable() {
                    return effectful.len();
                }
                // The value half of a pair moves with the instruction that writes it.
                let source = match (&inst.op, &inst.operands[..]) {
                    (Op::Pure(PureOp::Proj0), [pair]) => sched.iter().find(|i| i.dst == *pair),
                    _ => None,
                };
                let source = source.unwrap_or(inst);
                let kept: BTreeSet<VReg> = source
                    .operands
                    .iter()
                    .copied()
                    .filter(|&o| defined.contains(&o) || overwritten.contains(&(o, v)))
                    .filter(|o| read_until(o, source.dst) < Some(after_calls))
                    .collect();
                if kept.len() > 1 { current } else { after_calls }
            });

            // Cap: never move past a barrier that consumes this VReg.
            let cap = vreg_to_arg_of_barrier
                .get(&v)
                .copied()
                .unwrap_or(usize::MAX);
            let target = latest.min(cap);

            // Only increase (move later); never decrease below forward-pass minimum.
            if target > current && !outlives_its_operands(inst, target) {
                vreg_group.insert(v, target);
                changed = true;
            }
        }
    }
    vreg_group
}

/// How many leading barrier operands carry a role, for this effectful op.
///
/// The layout `populate_effectful_operands` writes, and which every later pass
/// preserves:
///
/// | op            | roles                                  | then                 |
/// |---------------|----------------------------------------|----------------------|
/// | `Load`        | address                                | folded Addr children |
/// | `Store`       | address, value                         | folded Addr children |
/// | `Sync`        | address, value, value                  | folded Addr children |
/// | `Call`        | arg 0 in ABI order, arg 1, ...         | folded Addr children |
///
/// A folded address ([`EffOperand::Folded`]) fills the address's place with its
/// components instead: the base if it is a register, then the index if it has
/// one -- zero, one or two roles, so a `Store`'s value is at
/// [`address_role_count`], not at 1.
///
/// A role operand is absent only when its class had no VReg at the barrier
/// point, in which case the whole list is shorter -- so a reader must bound-check
/// rather than assume the slot exists.
pub(crate) fn role_operand_count(op: &EffectfulOp) -> usize {
    match op {
        EffectfulOp::Load { addr, .. } => address_role_count(addr),
        EffectfulOp::Store { addr, .. } => address_role_count(addr) + 1,
        EffectfulOp::Sync { args, .. } | EffectfulOp::Call { args, .. } => args.len(),
        EffectfulOp::Branch { .. } | EffectfulOp::Jump { .. } | EffectfulOp::Ret { .. } => 0,
    }
}

/// How many roles a Load or Store address fills: one register, or a folded
/// address's components.
pub(crate) fn address_role_count(addr: &EffOperand) -> usize {
    match addr {
        EffOperand::Folded(f) => f.role_vregs().len(),
        EffOperand::Class(_) | EffOperand::Committed { .. } => 1,
    }
}

/// Populate effectful-op operands directly onto barrier instructions in the schedule.
///
/// For Load: addr VReg, then Addr children, on the existing `LoadResult`.
/// For Call with results: arg VRegs in ABI order, then Addr children, on the
/// existing `CallResult`.
/// For void Call: inserts a `VoidCallBarrier` with the arg VRegs.
/// For Store: inserts a `StoreBarrier` with addr, val, then Addr children.
/// For Sync: as a Call, on the `SyncResult` or a `SyncBarrier`.
///
/// Operands live directly on the barrier instruction so liveness analysis sees
/// them without separate pseudo-ops.
///
/// # The leading operands are positional, and that is load-bearing
///
/// `role_operand_count` names how many leading operands carry a role: the
/// address of a Load, the address and value of a Store, the arguments of a Call
/// in ABI order. Anything after them (the children of a folded `Addr`) is there
/// only to keep liveness honest.
///
/// This order is never disturbed, because lowering cannot work out from a set of
/// VRegs which one is the address. The splitter rewrites operands by index and
/// coalescing renames them in place, so both preserve roles.
///
/// Duplicates are removed only from the trailing liveness operands. A role
/// operand keeps its slot even when the same VReg fills two roles, as in
/// `*p = p`.
///
/// Nothing here resolves a class. Every VReg this writes -- the roles and the
/// result whose instruction the roles attach to -- is one linearization chose
/// and `cfg::commit_effectful_vregs` wrote into the CFG, so there is no second
/// answer for this to disagree with.
pub(super) fn populate_effectful_operands(
    schedule: &mut Vec<ScheduledInst>,
    non_term_ops: &[EffectfulOp],
    vreg_group: &mut BTreeMap<VReg, usize>,
    next_vreg: &mut u32,
) {
    // Build Addr-child lookup: for each VReg that defines an Addr node,
    // record its operand children.
    let addr_children: BTreeMap<VReg, Vec<VReg>> = schedule
        .iter()
        .filter(|inst| matches!(inst.op, Op::Pure(PureOp::Addr { .. })))
        .map(|inst| {
            let children: Vec<VReg> = inst
                .operands
                .iter()
                .copied()
                .filter(|v| v.0 != u32::MAX)
                .collect();
            (inst.dst, children)
        })
        .collect();

    // Collect markers to insert (for Store and void Call only).
    let mut markers: Vec<(usize, ScheduledInst)> = Vec::new();
    // An op reads nothing from a register only as a call or machine code without
    // arguments, a fence or a load from a fixed frame address (a folded stack slot, no index).
    debug_assert!(
        non_term_ops.iter().all(|op| role_operand_count(op) > 0
            || matches!(op, EffectfulOp::Call { args, .. } if args.is_empty())
            || matches!(
                op,
                EffectfulOp::Sync { op, .. } if op.operand_count() == 0
            )
            || matches!(
                op,
                EffectfulOp::Load {
                    addr: EffOperand::Folded(_),
                    ..
                }
            )),
        "every non-terminator effectful op must declare its role operand count"
    );

    for (barrier_k, op) in non_term_ops.iter().enumerate() {
        // The folded `Addr` children a role operand needs kept alive, appended
        // after the roles. Roles stay at their own index; only these trailing
        // liveness operands are deduped.
        let append_addr_children = |roles: Vec<VReg>| -> Vec<VReg> {
            let mut vregs = roles.clone();
            for role in &roles {
                if let Some(children) = addr_children.get(role) {
                    for &child in children {
                        if !vregs.contains(&child) {
                            vregs.push(child);
                        }
                    }
                }
            }
            vregs
        };

        // The role operands of an op whose operands the CFG states. Read, not
        // resolved: linearization chose the VReg and
        // `cfg::commit_effectful_vregs` wrote it into the CFG, so there
        // is no second answer here to disagree with the first.
        let committed_roles = |ops: &[&EffOperand]| -> Vec<VReg> {
            let mut roles = Vec::with_capacity(ops.len());
            for op in ops {
                // Dropping a role shifts every later one down an index, and
                // Lowering reads roles by index.
                debug_assert!(
                    !matches!(op, EffOperand::Class(_)),
                    "effectful operand {op:?} has no committed VReg; \
                     skipping it would shift the remaining roles"
                );
                roles.extend(op.role_vregs());
            }
            append_addr_children(roles)
        };

        // Append role-first operands to an existing barrier result instruction,
        // keeping the role prefix contiguous at the front.
        let append_operands = |inst: &mut ScheduledInst, vregs: Vec<VReg>| {
            let mut merged = vregs;
            for &existing in &inst.operands {
                if !merged.contains(&existing) {
                    merged.push(existing);
                }
            }
            inst.operands = merged;
        };

        let Some((operands, carrier)) = operands_and_carrier(op) else {
            continue;
        };
        let vregs = committed_roles(&operands);
        match carrier {
            Carrier::Result(result) => {
                if !vregs.is_empty() {
                    append_operands(defining_inst(schedule, result), vregs);
                }
            }
            // A constant stored to a fixed frame address reads no register.
            Carrier::Marker(PseudoOp::StoreBarrier) if vregs.is_empty() => {}
            Carrier::Marker(marker) => {
                let dst = VReg(*next_vreg);
                *next_vreg += 1;
                markers.push((
                    barrier_k,
                    ScheduledInst {
                        op: Op::Pseudo(marker),
                        dst,
                        operands: vregs,
                        line: Line::NONE,
                    },
                ));
            }
        }
    }

    // Insert markers (StoreBarrier, VoidCallBarrier) at the correct positions.
    // Each marker goes at the END of its barrier group (same logic as EffectfulUse).
    markers.reverse();
    for (barrier_k, marker) in markers {
        let insert_pos = schedule
            .iter()
            .rposition(|inst| {
                let g = vreg_group.get(&inst.dst).copied().unwrap_or(0);
                g <= barrier_k
            })
            .map(|p| p + 1)
            .unwrap_or(0);
        vreg_group.insert(marker.dst, barrier_k);
        schedule.insert(insert_pos, marker);
    }
}

/// The instruction an effectful op's operands go on.
enum Carrier<'a> {
    /// The one that defines this result of the op.
    Result(&'a EffOperand),
    /// A new one of this kind, for an op without a result. A call has one even when it
    /// reads nothing, so that the allocator sees which registers it overwrites.
    Marker(PseudoOp),
}

/// The operands of an effectful op in the order of their roles, and what carries them.
fn operands_and_carrier(op: &EffectfulOp) -> Option<(Vec<&EffOperand>, Carrier<'_>)> {
    let carrier =
        |result: Option<_>, marker| result.map_or_else(|| Carrier::Marker(marker), Carrier::Result);
    match op {
        EffectfulOp::Load { addr, result, .. } => Some((vec![addr], Carrier::Result(result))),
        EffectfulOp::Store { addr, val, .. } => {
            Some((vec![addr, val], Carrier::Marker(PseudoOp::StoreBarrier)))
        }
        EffectfulOp::Call {
            args,
            results,
            conv,
            ..
        } => {
            let marker = PseudoOp::VoidCallBarrier(*conv);
            Some((args.iter().collect(), carrier(results.first(), marker)))
        }
        EffectfulOp::Sync {
            op, args, result, ..
        } => {
            let marker = PseudoOp::SyncBarrier(*op);
            Some((args.iter().collect(), carrier(result.as_ref(), marker)))
        }
        _ => None,
    }
}

/// Returns the instruction defining an effectful op's result. Without it the op
/// would lose its operands, and the registers they are in could be reused before
/// the op reads them.
fn defining_inst<'a>(
    schedule: &'a mut [ScheduledInst],
    result: &EffOperand,
) -> &'a mut ScheduledInst {
    let vreg = result
        .vreg()
        .unwrap_or_else(|| panic!("result {result:?} has no committed VReg"));
    schedule
        .iter_mut()
        .find(|i| i.dst == vreg)
        .unwrap_or_else(|| panic!("no instruction defines {vreg:?}, the result {result:?}"))
}

/// The successor edges a terminator has, each with the arguments it passes.
pub(crate) fn terminator_edges(terminator: &EffectfulOp) -> SmallVec<[(BlockId, &TermArgs); 2]> {
    match terminator {
        EffectfulOp::Jump { target, args } => smallvec![(*target, args)],
        EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => smallvec![(*bb_true, true_args), (*bb_false, false_args)],
        _ => SmallVec::new(),
    }
}

/// The successor edges a terminator has, mutably.
pub(crate) fn terminator_edges_mut(
    terminator: &mut EffectfulOp,
) -> SmallVec<[(BlockId, &mut TermArgs); 2]> {
    match terminator {
        EffectfulOp::Jump { target, args } => smallvec![(*target, args)],
        EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => smallvec![(*bb_true, true_args), (*bb_false, false_args)],
        _ => SmallVec::new(),
    }
}

/// The `(successor, parameter index)` each terminator argument feeds, in the
/// argument numbering [`append_terminator_args`] defines.
///
/// A `Ret`'s value feeds no parameter, so a `Ret` yields nothing.
pub(crate) fn terminator_arg_destinations(terminator: &EffectfulOp) -> Vec<(BlockId, u32)> {
    terminator_edges(terminator)
        .into_iter()
        .flat_map(|(target, args)| (0..args.len() as u32).map(move |pidx| (target, pidx)))
        .collect()
}

/// The `ClassId` each terminator argument names, in the same numbering as
/// [`terminator_arg_destinations`].
///
/// The class outlives the VReg here: `TermArgs::Committed` stops being
/// maintained at the splitter, but which *expression* an argument is does not
/// change, and that is the only question a store-versus-no-store decision on an
/// edge can be answered by.
pub(crate) fn terminator_arg_classes(terminator: &EffectfulOp) -> Vec<ClassId> {
    terminator_edges(terminator)
        .into_iter()
        .flat_map(|(_, args)| args.class_ids().collect::<Vec<_>>())
        .collect()
}

/// Append the block's terminator arguments to its schedule as a single
/// [`Op::TerminatorArgs`] pseudo-instruction.
///
/// This is where the argument numbering every pass indexes by is defined: one
/// flat sequence per terminator, a Jump's args, then a Branch's `true_args`
/// followed by its `false_args`, or a Ret's value alone.
///
/// ONE OP CARRYING ALL ARGUMENTS, not one op per argument. Lowering emits an
/// edge's phi copies as a parallel copy (`sequentialize_copies`), which really
/// does need every source readable at one point, so a single op is what the
/// emitted code does. One op per argument instead says argument k dies at its
/// own pseudo-op; the allocator then reuses the registers and the copies read
/// stale values.
///
/// The clique a single op creates is therefore real, and the way to break it is
/// to take an argument out of the register file rather than to lie about
/// liveness: `SplitPlan::operand_removals` drops the operand for an argument
/// that travels through a stack slot instead.
///
/// This must run at the same point as [`populate_effectful_operands`] -- after
/// scheduling, before the splitter -- so that the splitter's operand rewriting
/// and coalescing's renaming both reach these operands. That is the entire
/// point: before this existed the terminator's arguments were `ClassId`s that
/// no rewrite touched, and three separate passes re-derived them from
/// `class_to_vreg`.
///
/// A block argument's VReg is not resolved here: it is read off the CFG's
/// [`TermArgs::Committed`], which `cfg::commit_terminator_arg_vregs` wrote once.
/// `BLITZ_DEBUG=phi` traces that choice there, where it is made.
///
/// A `Ret`'s value is the one argument still named by class, so it is the one
/// still resolved -- `Ret.val` stays a `ClassId` because lowering reads it to
/// materialize a constant return straight into the ABI register.
/// `param_override_vregs` is consulted for it and answers on no program
/// measured: it would take a `Ret` of this block's own parameter whose VReg
/// linearization minted fresh, which needs that parameter's class to have been
/// emitted by a non-dominating earlier block.
pub(super) fn append_terminator_args(
    schedule: &mut Vec<ScheduledInst>,
    terminator: &EffectfulOp,
    next_vreg: &mut u32,
) -> Result<(), String> {
    let mut operands: Vec<VReg> = Vec::new();
    match terminator {
        EffectfulOp::Jump { .. } | EffectfulOp::Branch { .. } => {
            for (_, args) in terminator_edges(terminator) {
                let committed = args.as_committed().ok_or_else(|| {
                    "terminator arguments were never committed to VRegs".to_string()
                })?;
                operands.extend(committed.iter().map(|a| a.vreg));
            }
        }
        EffectfulOp::Ret { val: Some(val), .. } => {
            // A value with no VReg has nothing for the return move to read.
            // Reporting it here names it; skipping it silently leaves the
            // function returning whatever the ABI register happened to hold.
            let vreg = val.vreg().ok_or_else(|| {
                format!(
                    "Ret value class {:?} was never committed to a VReg",
                    val.class()
                )
            })?;
            operands.push(vreg);
        }
        _ => {}
    }
    if operands.is_empty() {
        return Ok(());
    }

    let arg_indices: Vec<u32> = (0..operands.len() as u32).collect();
    let dst = VReg(*next_vreg);
    *next_vreg += 1;
    schedule.push(ScheduledInst {
        op: Op::Pseudo(PseudoOp::TerminatorArgs(arg_indices)),
        dst,
        operands,
        line: Line::NONE,
    });
    Ok(())
}

/// The terminator arguments a block's schedule carries, as `(arg_idx, vreg)`
/// pairs in argument order.
///
/// Empty for a block whose terminator takes no arguments, and missing an entry
/// for any argument the splitter routed through a stack slot -- so read it by
/// argument index, never by position.
/// Drop the terminator arguments at `arg_indices_to_drop`, keeping the argument
/// indices of the survivors.
///
/// A value routed through a stack slot holds no register, so naming it as an
/// operand would ask the allocator for one and put an unwritten register into
/// liveness. Removing the operand is how an argument leaves the register file
/// without anything else having to pretend it was never an argument: it keeps
/// its index, and lowering finds no operand under that index and emits the slot
/// access instead.
///
/// Keyed on the argument index, never on the operand's VReg. One VReg can fill
/// several argument positions -- an edge whose target has two parameters of the
/// same e-class passes it twice -- and only some of those destinations need be
/// routed. Dropping every operand that names the VReg then silently unhooks a
/// parameter nothing routed, leaving whatever the register happened to hold as
/// the value the target block reads.
pub(crate) fn remove_terminator_arg_operands(
    schedule: &mut [ScheduledInst],
    arg_indices_to_drop: &BTreeSet<u32>,
) {
    for inst in schedule.iter_mut() {
        let Op::Pseudo(PseudoOp::TerminatorArgs(arg_indices)) = &mut inst.op else {
            continue;
        };
        let keep: Vec<bool> = arg_indices
            .iter()
            .map(|idx| !arg_indices_to_drop.contains(idx))
            .collect();
        if keep.iter().all(|&k| k) {
            continue;
        }
        let mut i = 0;
        inst.operands.retain(|_| {
            i += 1;
            keep[i - 1]
        });
        let mut i = 0;
        arg_indices.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
}

pub(crate) fn terminator_arg_operands(schedule: &[ScheduledInst]) -> Vec<(u32, VReg)> {
    schedule
        .iter()
        .find_map(|inst| match &inst.op {
            Op::Pseudo(PseudoOp::TerminatorArgs(arg_indices)) => Some(
                arg_indices
                    .iter()
                    .copied()
                    .zip(inst.operands.iter().copied()),
            ),
            _ => None,
        })
        .map(|pairs| pairs.collect())
        .unwrap_or_default()
}

/// What each block's terminator consumes, per block index.
///
/// `Op::TerminatorArgs` is the record of that: a Jump's and a Branch's
/// arguments and a `Ret`'s value alike, since [`terminator_arg_classes`]
/// numbers all three the same way. Every pass that rewrites an operand rewrites
/// it there -- the splitter routes an argument through a slot and drops it, the
/// allocator's spill loop rematerializes one and renames it -- so the set is a
/// function of the schedules at the moment it is asked, and asking it of a
/// stale copy names a VReg those schedules no longer define.
pub(crate) fn terminator_uses(schedules: &[Vec<ScheduledInst>]) -> Vec<VRegSet> {
    schedules
        .iter()
        .map(|s| {
            terminator_arg_operands(s)
                .into_iter()
                .map(|(_, v)| v.0 as usize)
                .collect()
        })
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::call_conv::CallConv;
    use crate::ir::effectful::Symbol;
    use crate::ir::types::Type;
    use crate::test_utils::{inst, ret};

    fn committed(vreg: u32) -> EffOperand {
        EffOperand::Committed {
            class: ClassId(vreg),
            vreg: VReg(vreg),
        }
    }

    /// `populate_effectful_operands` over one block's ops, returning the schedule
    /// it produced. VReg numbering continues past the highest one the schedule
    /// already names.
    fn populate(mut schedule: Vec<ScheduledInst>, ops: &[EffectfulOp]) -> Vec<ScheduledInst> {
        let mut vreg_group: BTreeMap<VReg, usize> = BTreeMap::new();
        let mut next_vreg = schedule.iter().map(|i| i.dst.0 + 1).max().unwrap_or(0);
        populate_effectful_operands(&mut schedule, ops, &mut vreg_group, &mut next_vreg);
        schedule
    }

    fn operands_of(schedule: &[ScheduledInst], op: PseudoOp) -> Vec<VReg> {
        schedule
            .iter()
            .find(|i| i.op == Op::Pseudo(op.clone()))
            .unwrap_or_else(|| panic!("no {op:?} in the schedule"))
            .operands
            .clone()
    }

    /// The layout `populate_effectful_operands` writes is what
    /// `role_operand_count` names, so the two must agree op by op.
    #[test]
    fn role_operand_count_matches_the_layout() {
        assert_eq!(
            role_operand_count(&EffectfulOp::Load {
                addr: committed(0),
                ty: Type::I64,
                result: committed(1),
                line: Line::NONE
            }),
            1,
        );
        assert_eq!(
            role_operand_count(&EffectfulOp::Store {
                addr: committed(0),
                ty: Type::I64,
                val: committed(1),
                line: Line::NONE
            }),
            2,
        );
        assert_eq!(
            role_operand_count(&EffectfulOp::Call {
                func: Symbol::from("g"),
                args: vec![committed(0), committed(1), committed(2)],
                arg_tys: vec![Type::I64; 3],
                ret_tys: vec![],
                results: vec![],
                conv: CallConv::SysV,
                variadic: false,
                line: Line::NONE
            }),
            3,
        );
        assert_eq!(
            role_operand_count(&ret()),
            0,
            "a terminator has no role operands",
        );
    }

    /// `*p = p`: one VReg fills both roles, and the second occurrence must keep
    /// its slot. Deduping it makes the value's operand the address's, which is
    /// the shape every reconstruction heuristic got wrong.
    #[test]
    fn a_role_operand_keeps_its_slot_when_one_vreg_fills_two_roles() {
        let schedule = populate(
            vec![inst(Op::Pure(PureOp::Iconst(7, Type::I64)), 0, &[])],
            &[EffectfulOp::Store {
                addr: committed(0),
                ty: Type::I64,
                val: committed(0),
                line: Line::NONE,
            }],
        );
        assert_eq!(
            operands_of(&schedule, PseudoOp::StoreBarrier),
            vec![VReg(0), VReg(0)],
        );
    }

    /// Roles come first and in order; a folded `Addr`'s children follow them,
    /// deduped, and are there only to keep liveness honest.
    #[test]
    fn addr_children_follow_the_roles_and_are_deduped() {
        let schedule = populate(
            vec![
                inst(Op::Pure(PureOp::Iconst(1, Type::I64)), 0, &[]),
                inst(Op::Pure(PureOp::Addr { scale: 1, disp: 0 }), 1, &[0, 0]),
                inst(Op::Pure(PureOp::Iconst(2, Type::I64)), 2, &[]),
            ],
            &[EffectfulOp::Store {
                addr: committed(1),
                ty: Type::I64,
                val: committed(2),
                line: Line::NONE,
            }],
        );
        assert_eq!(
            operands_of(&schedule, PseudoOp::StoreBarrier),
            vec![VReg(1), VReg(2), VReg(0)],
            "address, value, then the address's one distinct child",
        );
    }

    /// A void call gets a barrier even with no arguments: it is the marker that
    /// tells the allocator a call clobbers here.
    #[test]
    fn a_void_call_with_no_arguments_still_gets_a_barrier() {
        let schedule = populate(
            vec![],
            &[EffectfulOp::Call {
                func: Symbol::from("g"),
                args: vec![],
                arg_tys: vec![],
                ret_tys: vec![],
                results: vec![],
                conv: CallConv::SysV,
                variadic: false,
                line: Line::NONE,
            }],
        );
        assert!(operands_of(&schedule, PseudoOp::VoidCallBarrier(CallConv::SysV)).is_empty());
    }

    /// A call's arguments land on the existing `CallResult` in ABI order, ahead
    /// of whatever the instruction already carried.
    #[test]
    fn call_arguments_lead_the_result_instruction_in_abi_order() {
        let schedule = populate(
            vec![
                inst(Op::Pure(PureOp::Iconst(1, Type::I64)), 0, &[]),
                inst(Op::Pure(PureOp::Iconst(2, Type::I64)), 1, &[]),
                inst(
                    Op::Pseudo(PseudoOp::CallResult(0, Type::I64, CallConv::SysV)),
                    2,
                    &[1],
                ),
            ],
            &[EffectfulOp::Call {
                func: Symbol::from("g"),
                args: vec![committed(1), committed(0)],
                arg_tys: vec![Type::I64; 2],
                ret_tys: vec![Type::I64],
                results: vec![committed(2)],
                conv: CallConv::SysV,
                variadic: false,
                line: Line::NONE,
            }],
        );
        assert_eq!(
            operands_of(
                &schedule,
                PseudoOp::CallResult(0, Type::I64, CallConv::SysV)
            ),
            vec![VReg(1), VReg(0)],
        );
    }
}
