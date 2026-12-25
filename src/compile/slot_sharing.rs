//! The frame slots of an allocated function, given to as many values as can share them.
//!
//! The splitter and the allocator mint a slot per value they spill and per block parameter
//! they route. A variable of the source is one such value per join it crosses, and each join
//! then copies it from slot to slot. Two slots whose contents are never needed at once can be
//! one. Those that are copied to each other come first, since the copy then goes away, and
//! the rest are coloured to keep the frame small.
//!
//! This is Chaitin's rule on slots: a store interferes with every slot that is read later
//! with what it holds there, except one that holds the stored value itself.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use crate::egraph::extract::VReg;
use crate::ir::op::{Op, PseudoOp};
use crate::regalloc::coalesce::CoalesceAliases;
use crate::regalloc::slots::{CELL_BYTES, SlotOwner};
use crate::regalloc::{Allocation, Assignment, SlotAllocator, VRegBitSet};
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;

use super::cfg::block_loop_depths;
use super::slot_args::{SlotLiveness, remove_arguments, slot_args, slot_key};
use super::state::FnState;

/// Renames the slots of the function so that values share them, and removes the stores, the
/// loads and the edge copies this leaves without a purpose.
///
/// A function that a call can return to twice keeps its slots: the second return reads what
/// was in them at the first, which no path of the CFG shows.
pub(super) fn share_slots(st: &mut FnState, regs: &mut Allocation) {
    if st.slots.count() == 0 || st.func.calls_returning_twice {
        return;
    }
    // The helpers on slots read the schedules of the state, and the allocated ones are the
    // allocator's until lowering.
    std::mem::swap(&mut st.schedules, &mut regs.per_block_insts);
    let mut slots = Slots::new(st, regs);
    slots.scan(st, &regs.coalesce_aliases);
    slots.join_copies();
    let renamed = slots.colour(&mut st.slots);
    rename(st, regs, &renamed);
    remove_idle_traffic(st, &regs.coalesce_aliases);
    std::mem::swap(&mut st.schedules, &mut regs.per_block_insts);
}

/// The slots that hold each value at a point of a block.
#[derive(Default)]
struct Held {
    value_of: HashMap<u32, VReg>,
    slots_of: HashMap<VReg, Vec<u32>>,
}

impl Held {
    fn forget_value(&mut self, value: VReg) {
        for slot in self.slots_of.remove(&value).unwrap_or_default() {
            self.value_of.remove(&slot);
        }
    }

    fn set(&mut self, slot: u32, value: VReg) {
        if let Some(old) = self.value_of.insert(slot, value) {
            let holders = self.slots_of.get_mut(&old).expect("a held value has slots");
            holders.retain(|&holder| holder != slot);
        }
        self.slots_of.entry(value).or_default().push(slot);
    }

    fn slots(&self, value: VReg) -> &[u32] {
        self.slots_of.get(&value).map_or(&[], Vec::as_slice)
    }

    /// Follows one instruction.
    fn step(&mut self, inst: &ScheduledInst, aliases: &CoalesceAliases) {
        match access(inst) {
            Some(Access::Store(slot)) => self.set(slot, aliases.resolve(inst.operands[0])),
            Some(Access::Load(slot)) => {
                let value = aliases.resolve(inst.dst);
                self.forget_value(value);
                self.set(slot, value);
            }
            None => self.forget_value(aliases.resolve(inst.dst)),
        }
    }
}

enum Access {
    Load(u32),
    Store(u32),
}

fn access(inst: &ScheduledInst) -> Option<Access> {
    let slot = inst.op.spill_slot()? as u32;
    Some(if inst.op.is_spill_store() {
        Access::Store(slot)
    } else {
        Access::Load(slot)
    })
}

/// What decides which slots become one.
struct Slots {
    /// The width of each slot, and 0 for an index that names none.
    bytes: Vec<u32>,
    /// The slots an instruction reads as an operand in memory. They keep a cell of their own.
    pinned: VRegBitSet,
    /// The slots that hold something else while this one is needed.
    apart: Vec<VRegBitSet>,
    /// How often each slot is stored or loaded, by loop depth.
    weight: Vec<u64>,
    /// Pairs of slots where one is copied to the other, with how often.
    copies: BTreeMap<(u32, u32), u64>,
    /// The slot each was joined to, or itself.
    joined: Vec<u32>,
}

impl Slots {
    fn new(st: &FnState, regs: &Allocation) -> Self {
        let count = st.slots.count();
        let in_memory = regs.assignment.values().filter_map(|place| place.slot());
        Slots {
            bytes: (0..count)
                .map(|slot| st.slots.bytes(slot).unwrap_or(0))
                .collect(),
            pinned: in_memory.map(VReg).collect(),
            apart: vec![VRegBitSet::default(); count as usize],
            weight: vec![0; count as usize],
            copies: BTreeMap::new(),
            joined: (0..count).collect(),
        }
    }

    /// Finds which slots have to stay apart and which are copied to each other, and removes
    /// the stores that nothing reads.
    fn scan(&mut self, st: &mut FnState, aliases: &CoalesceAliases) {
        let live = SlotLiveness::of(st);
        let depths = block_loop_depths(st.func);
        for (block_idx, &depth) in depths.iter().enumerate() {
            let times = 8u64.pow(depth.min(8));
            // The other slots that hold the value of each store, in the order of the stores.
            let mut held = Held::default();
            let mut same: Vec<Vec<u32>> = Vec::new();
            for inst in &st.schedules[block_idx] {
                if let Some(Access::Store(_)) = access(inst) {
                    same.push(held.slots(aliases.resolve(inst.operands[0])).to_vec());
                }
                held.step(inst, aliases);
            }
            self.scan_edges(st, aliases, &live, block_idx, &held, times);

            let mut needed = live.live_out(block_idx);
            let mut idle = Vec::new();
            for (at, inst) in st.schedules[block_idx].iter().enumerate().rev() {
                let Some(access) = access(inst) else {
                    continue;
                };
                match access {
                    Access::Load(slot) => {
                        self.weight[slot as usize] += times;
                        needed.insert(VReg(slot));
                    }
                    Access::Store(slot) => {
                        let same = same.pop().expect("one entry per store");
                        if !needed.contains(VReg(slot)) && !self.pinned.contains(VReg(slot)) {
                            idle.push(at);
                            continue;
                        }
                        self.weight[slot as usize] += times;
                        needed.remove(VReg(slot));
                        self.write(slot, &needed, &same, times);
                    }
                }
            }
            if !idle.is_empty() {
                trace::fired("idle-spill-store");
                for at in idle {
                    st.schedules[block_idx].remove(at);
                }
            }
        }
        for slot in 0..self.apart.len() {
            self.apart[slot].remove(VReg(slot as u32));
            for other in self.apart[slot].clone().iter() {
                self.apart[other.0 as usize].insert(VReg(slot as u32));
            }
        }
    }

    /// Notes that `slot` is written while `needed` are, with a value that `same` hold too.
    fn write(&mut self, slot: u32, needed: &VRegBitSet, same: &[u32], times: u64) {
        let mut others = needed.clone();
        for &holder in same {
            others.remove(VReg(holder));
            if holder != slot {
                let pair = (slot.min(holder), slot.max(holder));
                *self.copies.entry(pair).or_default() += times;
            }
        }
        self.apart[slot as usize].union_with(&others);
    }

    /// Does so for the copies on the edges out of a block. They happen at once, so each is
    /// apart from all the others write, and from what the others read.
    fn scan_edges(
        &mut self,
        st: &FnState,
        aliases: &CoalesceAliases,
        live: &SlotLiveness,
        block_idx: usize,
        held: &Held,
        times: u64,
    ) {
        let values: HashMap<u32, VReg> = slot_args(st, block_idx)
            .iter()
            .map(|arg| (arg.arg_idx, aliases.resolve(arg.vreg)))
            .collect();
        for edge in live.edges(block_idx) {
            let written: VRegBitSet = edge
                .writes
                .iter()
                .map(|&(_, slot)| slot_key(slot))
                .collect();
            let sources: Vec<Option<u32>> = edge
                .writes
                .iter()
                .map(|&(arg_idx, _)| st.parked_args.get(&(block_idx, arg_idx)))
                .map(|parked| parked.map(|&slot| slot as u32))
                .collect();
            for (&(arg_idx, slot), source) in edge.writes.iter().zip(&sources) {
                let value = match source {
                    Some(source) => held.value_of.get(source).copied(),
                    None => values.get(&arg_idx).copied(),
                };
                let holders = value.map_or(&[][..], |value| held.slots(value));
                let same: Vec<u32> = holders
                    .iter()
                    .chain(source)
                    .copied()
                    .filter(|&holder| !written.contains(VReg(holder)))
                    .collect();
                let mut needed = live.live_in(edge.target).clone();
                needed.union_with(&written);
                needed.extend(sources.iter().flatten().map(|&source| VReg(source)));
                self.weight[slot as usize] += times;
                self.write(slot as u32, &needed, &same, times);
            }
        }
    }

    fn representative(&self, mut slot: u32) -> u32 {
        while self.joined[slot as usize] != slot {
            slot = self.joined[slot as usize];
        }
        slot
    }

    /// Makes one slot of the two ends of a copy, the most frequent copies first.
    fn join_copies(&mut self) {
        let mut copies: Vec<_> = std::mem::take(&mut self.copies).into_iter().collect();
        copies.sort_by_key(|&(pair, times)| (Reverse(times), pair));
        for ((a, b), _) in copies {
            let (a, b) = (self.representative(a), self.representative(b));
            let differ = self.bytes[a as usize] != self.bytes[b as usize];
            let pinned = self.pinned.contains(VReg(a)) || self.pinned.contains(VReg(b));
            if a == b || differ || pinned || self.apart[a as usize].contains(VReg(b)) {
                continue;
            }
            trace::fired("shared-slot");
            self.joined[b as usize] = a;
            self.weight[a as usize] += self.weight[b as usize];
            let others = std::mem::take(&mut self.apart[b as usize]);
            for other in others.iter() {
                self.apart[other.0 as usize].remove(VReg(b));
                self.apart[other.0 as usize].insert(VReg(a));
            }
            self.apart[a as usize].union_with(&others);
        }
    }

    /// Gives every slot its place in a new frame, the most used ones first, and returns the
    /// new index of each. Slots of one width share places with each other only, so that an
    /// index still has one width.
    fn colour(&self, slots: &mut SlotAllocator) -> Vec<Option<u32>> {
        let count = self.bytes.len() as u32;
        let mut order: Vec<u32> = (0..count)
            .filter(|&slot| self.bytes[slot as usize] != 0 && self.joined[slot as usize] == slot)
            .collect();
        order.sort_by_key(|&slot| (Reverse(self.weight[slot as usize]), slot));

        // The place of each slot among those of its width.
        let mut places: Vec<Option<u32>> = vec![None; count as usize];
        let mut frame: BTreeMap<u32, Vec<SlotOwner>> = BTreeMap::new();
        for &slot in &order {
            let bytes = self.bytes[slot as usize];
            let owner = slots.owner(slot).expect("the slot has a width");
            let of_width = frame.entry(bytes).or_default();
            if self.pinned.contains(VReg(slot)) {
                continue;
            }
            let mut taken = vec![false; of_width.len()];
            for other in self.apart[slot as usize].iter() {
                let same_width = self.bytes[other.0 as usize] == bytes;
                if let Some(place) = places[other.0 as usize].filter(|_| same_width) {
                    taken[place as usize] = true;
                }
            }
            let free = taken.iter().position(|taken| !taken);
            let place = free.unwrap_or_else(|| {
                of_width.push(owner);
                of_width.len() - 1
            });
            places[slot as usize] = Some(place as u32);
        }

        let mut laid_out = SlotAllocator::new();
        let index: BTreeMap<u32, Vec<u32>> = frame
            .iter()
            .map(|(&bytes, owners)| {
                let of_width = owners
                    .iter()
                    .map(|&owner| laid_out.alloc_bytes(owner, bytes));
                (bytes, of_width.collect())
            })
            .collect();
        let mut renamed = vec![None; count as usize];
        for &slot in &order {
            let bytes = self.bytes[slot as usize];
            renamed[slot as usize] = Some(match places[slot as usize] {
                Some(place) => index[&bytes][place as usize],
                None => {
                    let owner = slots.owner(slot).expect("the slot has a width");
                    laid_out.alloc_bytes(owner, bytes)
                }
            });
        }
        for slot in 0..count {
            renamed[slot as usize] = renamed[self.representative(slot) as usize];
        }
        debug_assert!(laid_out.count() * CELL_BYTES <= slots.count() * CELL_BYTES);
        *slots = laid_out;
        renamed
    }
}

/// Writes the new index of every slot wherever one is named.
fn rename(st: &mut FnState, regs: &mut Allocation, renamed: &[Option<u32>]) {
    let new =
        |slot: i64| i64::from(renamed[slot as usize].expect("a slot that is named has a place"));
    for inst in st.schedules.iter_mut().flatten() {
        if let Op::Pseudo(
            PseudoOp::SpillStore(slot)
            | PseudoOp::SpillLoad(slot)
            | PseudoOp::XmmSpillStore(slot)
            | PseudoOp::XmmSpillLoad(slot),
        ) = &mut inst.op
        {
            *slot = new(*slot);
        }
    }
    for param in st.slot_params.values_mut() {
        param.slot = new(param.slot);
    }
    for slot in st.parked_args.values_mut() {
        *slot = new(*slot);
    }
    for place in regs.assignment.values_mut() {
        if let Assignment::Slot(slot) = place {
            *slot = new(i64::from(*slot)) as u32;
        }
    }
}

/// Removes the stores and the edge copies of what the slot holds already, and the loads that
/// only they read.
fn remove_idle_traffic(st: &mut FnState, aliases: &CoalesceAliases) {
    let mut freed: Vec<VReg> = Vec::new();
    for block_idx in 0..st.func.blocks.len() {
        let mut held = Held::default();
        st.schedules[block_idx].retain(|inst| {
            if let Some(Access::Store(slot)) = access(inst) {
                let value = aliases.resolve(inst.operands[0]);
                if held.value_of.get(&slot) == Some(&value) {
                    freed.push(value);
                    return false;
                }
            }
            held.step(inst, aliases);
            true
        });
        let mut args = slot_args(st, block_idx);
        args.retain(|arg| {
            held.value_of.get(&(arg.info.slot as u32)) == Some(&aliases.resolve(arg.vreg))
        });
        freed.extend(args.iter().map(|arg| aliases.resolve(arg.vreg)));
        remove_arguments(st, block_idx, args.iter());
    }
    let (func, slot_params) = (st.func, &st.slot_params);
    st.parked_args.retain(|&(block_idx, arg_idx), slot| {
        let terminator = func.blocks[block_idx].ops.last();
        let dests = super::barrier::terminator_arg_destinations(
            terminator.expect("block must have terminator"),
        );
        slot_params[&dests[arg_idx as usize]].slot != *slot
    });
    if freed.is_empty() {
        return;
    }
    trace::fired("idle-slot-copy");
    let mut unread: VRegBitSet = freed.into_iter().collect();
    for inst in st.schedules.iter().flatten() {
        for &operand in &inst.operands {
            unread.remove(aliases.resolve(operand));
        }
    }
    for sched in &mut st.schedules {
        sched.retain(|inst| {
            !matches!(access(inst), Some(Access::Load(_)))
                || !unread.contains(aliases.resolve(inst.dst))
        });
    }
}
