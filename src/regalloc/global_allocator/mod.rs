//! The `-O1` register allocator: graph colouring over a whole function.
//!
//! [`allocate_global`] merges the two ends of every copy it can
//! (`regalloc::coalesce`), then runs an [`Attempt`]. Each round of an attempt
//! builds the interference graph and colours it, and where that does not fit
//! spills a few values and goes again.
//!
//! - `graph`: the interference graph, and the phantom nodes that stand for
//!   registers an instruction overwrites
//! - `pins`: the values an ABI or an encoding wants in one register
//! - `copies`: the copies lowering would emit for two-address instructions
//! - `colour`: colouring, and what did not fit
//! - `spill_choice`: which values a round spills
//! - `report`: failure messages and traces
//!
//! The splitter (`compile::split`) runs first and places a spill better than the
//! loop here does. The loop makes allocation succeed on what the splitter leaves.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::types::Type;
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;
use crate::x86::abi::CALLEE_SAVED;
use crate::x86::reg::Reg;

use super::coalesce::{CoalesceAliases, coalesce};
use super::interference::VRegSet;
use super::spill::{insert_spills_global, route_call_args_to_slots};
use super::{
    AllocRequest, Allocation, Assignment, SlotAllocator, build_vreg_classes_from_all_blocks,
    first_unused_vreg,
};

mod colour;
mod copies;
mod graph;
mod pins;
mod report;
mod spill_choice;

#[cfg(test)]
mod tests;

use colour::{Colouring, colour};
use graph::Interference;
use pins::Pins;

/// How many times the allocator will spill and recolour before giving up.
///
/// A round leaves each value it spills one store and a reload per use, so the next
/// one has less to place. The limit is a backstop for a shape that does not
/// converge.
pub const MAX_GLOBAL_SPILL_ROUNDS: usize = 10;

/// How many times a failed colouring may take merges back before the function is
/// reported as not fitting. Each retry denies at least one more.
const MAX_UNCOALESCE_RETRIES: usize = 4;

/// Colours the function, taking merges back where the colouring blames them.
///
/// `coalesce` merges every copy whose ends do not interfere, which is more than
/// the graph can always take, since a merged node has the neighbours of all its
/// members. Where that overflows the registers, the attempt is thrown away and
/// made again with the merges it blames denied. A merge renames a VReg in every
/// schedule, parameter list and pin, so there is no undoing one in place.
///
/// `spill_rounds` bounds the spill loop. Zero makes this a probe, which colours
/// once and says whether the function fits. The caller can then relieve pressure
/// with the splitter first.
///
/// `slots` is the function's one slot allocator. A failure leaves it as it was.
pub fn allocate_global(
    request: &AllocRequest,
    slots: &mut SlotAllocator,
    vreg_types: &mut BTreeMap<VReg, Type>,
    spill_rounds: usize,
) -> Result<Allocation, String> {
    // The phi copies first. A merge only makes the next one harder, and lowering
    // cannot fold an edge's copy into an instruction.
    let copy_pairs: Vec<(usize, usize)> = request
        .copy_pairs
        .iter()
        .copied()
        .chain(copies::two_address_pairs(request.schedules))
        .map(|(src, dst)| (src.0 as usize, dst.0 as usize))
        .collect();
    let unmerged = Interference::build(
        request,
        request.schedules,
        request.block_params,
        &VRegSet::new(),
    );
    let pins = Pins::new(request, request.schedules, &CoalesceAliases::default());

    let slot_mark = slots.count();
    let mut deny: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut retries = 0;
    loop {
        let merged = coalesce(&unmerged.graph, &copy_pairs, pins.registers(), &deny);
        let aliases = CoalesceAliases::new(&merged);
        let attempt = Attempt::new(request, slots, vreg_types, aliases.clone());
        let failure = match attempt.run(spill_rounds) {
            Ok(allocation) => return Ok(allocation),
            Err(failure) => failure,
        };
        // The spills those slots were for are discarded with the attempt.
        slots.rollback_to(slot_mark);

        // The narrowest set of merges that offers anything not denied already.
        // Taking back those around a whole clique costs copies that a further split
        // may not, so a probe leaves that to the final call.
        let groups = [&failure.over_budget, &failure.conflict];
        let tiers = if spill_rounds == 0 { 1 } else { groups.len() };
        let blamed = groups[..tiers]
            .iter()
            .map(|groups| {
                let mut pairs = copies::merges_behind(groups, &copy_pairs, &aliases);
                pairs.retain(|pair| !deny.contains(pair));
                pairs
            })
            .find(|pairs| !pairs.is_empty());
        let Some(blamed) = blamed.filter(|_| retries < MAX_UNCOALESCE_RETRIES) else {
            return Err(failure.message);
        };
        retries += 1;
        deny.extend(&blamed);
        if trace::enabled_for("coalesce", request.func_name) {
            tracing::debug!(
                target: "blitz::coalesce",
                "[{}] did not colour; retry {retries} denies {} more merge(s), {} in total",
                request.func_name,
                blamed.len(),
                deny.len(),
            );
        }
    }
}

/// An attempt that did not fit.
struct AllocFailure {
    message: String,
    /// The VRegs no register was left for.
    over_budget: Vec<VReg>,
    /// Those, and the values that together left them none.
    conflict: Vec<VReg>,
}

/// One try at allocating the function, with the merges already decided.
///
/// Every name here is a merged one. [`Attempt::aliases`] is how a name of the
/// request becomes one.
struct Attempt<'a> {
    request: &'a AllocRequest<'a>,
    slots: &'a mut SlotAllocator,
    vreg_types: &'a mut BTreeMap<VReg, Type>,
    aliases: CoalesceAliases,
    schedules: Vec<Vec<ScheduledInst>>,
    /// The parameters of each block. Phi copies on the edges write them, so the
    /// schedules cannot say which they are.
    block_params: Vec<VRegSet>,
    /// The first VReg number nothing uses.
    next_vreg: u32,
    /// The call arguments that live in a slot, which the call pushes from memory.
    slot_resident: BTreeMap<VReg, u32>,
    /// What earlier rounds spilled, and the reloads that made. The first is live
    /// only up to its store and the second only at its use. Spilling either again
    /// would move nothing.
    spilled: BTreeSet<VReg>,
}

impl<'a> Attempt<'a> {
    fn new(
        request: &'a AllocRequest<'a>,
        slots: &'a mut SlotAllocator,
        vreg_types: &'a mut BTreeMap<VReg, Type>,
        aliases: CoalesceAliases,
    ) -> Self {
        let rename_all = |sched: &Vec<ScheduledInst>| aliases.apply(sched);
        let rename_set = |set: &VRegSet| aliases.apply_to_set(set);
        Attempt {
            schedules: request.schedules.iter().map(rename_all).collect(),
            block_params: request.block_params.iter().map(rename_set).collect(),
            next_vreg: first_unused_vreg(request.schedules),
            slot_resident: BTreeMap::new(),
            spilled: BTreeSet::new(),
            request,
            slots,
            vreg_types,
            aliases,
        }
    }

    fn run(mut self, spill_rounds: usize) -> Result<Allocation, AllocFailure> {
        let uses_frame_pointer = self.request.uses_frame_pointer;
        let mut last_overshoot: Option<u32> = None;
        let mut tried_stack_args = false;
        let mut round = 0;
        loop {
            let in_slots = self.slot_resident.keys().map(|v| v.0 as usize).collect();
            let mut interference =
                Interference::build(self.request, &self.schedules, &self.block_params, &in_slots);
            let phantoms = interference.add_clobber_phantoms(&self.schedules, uses_frame_pointer);
            let (pinned, unpinned_params) = Pins::new(self.request, &self.schedules, &self.aliases)
                .into_colours(&interference.graph, phantoms, uses_frame_pointer);
            let colouring = colour(
                &self.schedules,
                &interference.graph,
                &pinned,
                uses_frame_pointer,
            );
            if colouring.fits() {
                return Ok(self.finish(colouring, unpinned_params));
            }

            // A call reads all its arguments at once, so spilling cannot help one
            // with more of them than there are registers. This removes a register
            // the program never needed, and does not count as a spill round.
            if !tried_stack_args {
                tried_stack_args = true;
                if self.route_stack_args(&colouring) {
                    continue;
                }
            }

            let chosen = self.choose_spills(&interference, &colouring);
            let overshoot = colouring.gpr_overshoot + colouring.xmm_overshoot;
            // A round that leaves the overshoot where it was has still moved, since
            // no value is spilled twice. One that raises it is not going to end.
            let stuck = if last_overshoot.is_some_and(|last| overshoot > last) {
                Some(report::Stuck::Growing)
            } else if chosen.is_empty() {
                Some(report::Stuck::NothingToSpill)
            } else if round == spill_rounds {
                Some(report::Stuck::OutOfRounds)
            } else {
                None
            };
            if let Some(stuck) = stuck {
                let message =
                    self.failure_message(stuck, round, &interference, &colouring, chosen.len());
                return Err(AllocFailure {
                    message,
                    over_budget: colouring.over_budget,
                    conflict: colouring.conflict,
                });
            }
            self.trace_spills(round, &colouring, &chosen);
            self.spill(&chosen);
            last_overshoot = Some(overshoot);
            round += 1;
        }
    }

    fn spill(&mut self, chosen: &BTreeSet<usize>) {
        let first_reload = self.next_vreg;
        let classes = build_vreg_classes_from_all_blocks(&self.schedules);
        insert_spills_global(
            &mut self.schedules,
            chosen,
            self.slots,
            &mut self.next_vreg,
            &classes,
            self.vreg_types,
        );
        self.spilled.extend(chosen.iter().map(|&v| VReg(v as u32)));
        self.spilled
            .extend((first_reload..self.next_vreg).map(VReg));
    }

    /// Moves the call arguments the ABI passes on the stack into slots, where the
    /// call can push them from. Returns whether there were any.
    fn route_stack_args(&mut self, colouring: &Colouring) -> bool {
        let call_args = self.request.call_args;
        // Merging can give a stack argument and a register argument one name, and
        // the value then has to stay in its register.
        let in_reg: BTreeSet<VReg> = call_args
            .in_reg
            .iter()
            .map(|&v| self.aliases.resolve(v))
            .collect();
        let targets: BTreeSet<VReg> = call_args
            .on_stack
            .iter()
            .map(|&v| self.aliases.resolve(v))
            .filter(|v| !in_reg.contains(v))
            .collect();
        if targets.is_empty() {
            return false;
        }
        let classes = build_vreg_classes_from_all_blocks(&self.schedules);
        let routed = route_call_args_to_slots(
            &mut self.schedules,
            &targets,
            self.slots,
            &mut self.next_vreg,
            &classes,
            self.vreg_types,
        );
        if !routed.is_empty() && trace::enabled_for("regalloc", self.request.func_name) {
            tracing::debug!(
                target: "blitz::regalloc",
                "[{}] routed {} stack call argument(s) through slots (gpr_overshoot={}, \
                 xmm_overshoot={})",
                self.request.func_name,
                routed.len(),
                colouring.gpr_overshoot,
                colouring.xmm_overshoot,
            );
        }
        let any = !routed.is_empty();
        self.slot_resident.extend(routed);
        any
    }

    fn finish(self, colouring: Colouring, unprecolored_params: Vec<(VReg, Reg)>) -> Allocation {
        let used: BTreeSet<Reg> = colouring
            .registers
            .values()
            .copied()
            .filter(|reg| CALLEE_SAVED.contains(reg))
            .collect();
        let in_registers = colouring
            .registers
            .into_iter()
            .map(|(vreg, reg)| (vreg, Assignment::Reg(reg)));
        let in_slots = self
            .slot_resident
            .into_iter()
            .map(|(vreg, slot)| (vreg, Assignment::Slot(slot)));
        Allocation {
            per_block_insts: self.schedules,
            assignment: in_registers.chain(in_slots).collect(),
            callee_saved_used: used.into_iter().collect(),
            unprecolored_params,
            coalesce_aliases: self.aliases,
        }
    }
}
