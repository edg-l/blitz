//! Spilled values read from a register that has room for them.
//!
//! Values are spilled by an estimate of what will not fit, one point at a time, and reloaded at
//! each use. Once the code is final, a register is often free from one of those reads to the
//! next, through a whole loop, or for as long as the value is needed.
//!
//! For one slot, a register *holds* it at a point when on every way there it was loaded from the
//! slot, stored to it or copied beside such an access, and neither was written since. A load
//! where some register holds the slot is a copy of that register, or nothing where it is the
//! very one. In front of a loop the slot is loaded once more where that spares loads inside.
//! Where ways meet and only some of them bring the slot in a register, the others load it.
//! Memory stays right all along, as every store is still made. Those that nothing reads any
//! more go at the end.
//!
//! **Why a register needs to be free only where it takes the value.** What it held is dead
//! there, so on every way on it is written before it is read, and that write ends the claim.
//! A claim that is used makes the register live, which keeps the next slot off it.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use crate::emit::dead_inst::{Exit, live_out_sets};
use crate::regalloc::slots::CELL_BYTES;
use crate::trace;
use crate::verify::{block_leaders, build_cfg};
use crate::x86::addr::Addr;
use crate::x86::inst::{LabelId, MachInst, OpSize, Operand};
use crate::x86::reg::{Reg, RegClass, RegSet};

/// The part of the frame that holds spilled values.
#[derive(Clone, Copy)]
pub struct SpillArea {
    pub base: Reg,
    /// How far the first cell is from `base`.
    pub offset: i32,
    pub cells: u32,
}

/// What a function may use, and how often its code runs.
pub struct Limits<'a> {
    pub area: SpillArea,
    /// The registers that may be written without being saved first.
    pub usable: RegSet,
    pub exit: Exit,
    /// How often each instruction runs, as a guess.
    pub weights: &'a [i64],
}

/// What changes beside the instructions rewritten in place.
#[derive(Default)]
pub struct Edits {
    pub removed: BTreeSet<usize>,
    /// What goes in front of an instruction, and in front of the labels bound there.
    pub before: BTreeMap<usize, Vec<MachInst>>,
    /// What goes right behind an instruction, in front of the labels bound there.
    pub after: BTreeMap<usize, Vec<MachInst>>,
}

/// How a slot is moved. Both ends of a slot are of one kind.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Word,
    Double,
    Vector,
}

impl Kind {
    fn class(self) -> RegClass {
        match self {
            Kind::Word => RegClass::GPR,
            Kind::Double | Kind::Vector => RegClass::XMM,
        }
    }

    fn cells(self) -> usize {
        match self {
            Kind::Word | Kind::Double => 1,
            Kind::Vector => 2,
        }
    }

    fn load(self, dst: Reg, addr: Addr) -> MachInst {
        let dst = Operand::Reg(dst);
        match self {
            Kind::Word => MachInst::MovRM {
                size: OpSize::S64,
                dst,
                addr,
            },
            Kind::Double => MachInst::MovsdRM { dst, addr },
            Kind::Vector => MachInst::MovdquRM { dst, addr },
        }
    }

    fn copy(self, dst: Reg, src: Reg) -> MachInst {
        let (dst, src) = (Operand::Reg(dst), Operand::Reg(src));
        match self {
            Kind::Word => MachInst::MovRR {
                size: OpSize::S64,
                dst,
                src,
            },
            Kind::Double | Kind::Vector => MachInst::MovapsRR { dst, src },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Move {
    Load(Reg),
    Store(Reg),
    /// A load that has become a copy.
    Copied(Reg),
}

/// One move between a slot and a register.
#[derive(Clone, Debug)]
struct Access {
    at: usize,
    what: Move,
    /// The registers that hold the slot in front of it.
    held: RegSet,
    /// Those whose hold on the slot is used behind it.
    wanted: RegSet,
}

struct Slot {
    kind: Kind,
    addr: Addr,
    /// Ascending.
    accesses: Vec<Access>,
}

/// A way from the end of one block into another where an instruction can be put that runs on no
/// other way.
#[derive(Clone, Copy)]
struct Entry {
    from: usize,
    to: usize,
    /// Whether the jump at the end of `from` is what takes it.
    jumps: bool,
    /// Whether it leads into a loop from in front of it.
    into_loop: bool,
}

/// Which registers hold one slot at each block's borders, and whose hold is used.
///
/// Only the blocks of the slot's [`Region`] say anything. `wanted_in` is empty elsewhere.
#[derive(Default)]
struct Holds {
    held_in: Vec<RegSet>,
    held_out: Vec<RegSet>,
    wanted_in: Vec<RegSet>,
}

/// The blocks that matter to one slot: those with an access, and those in front of which it holds
/// something that is read later. Every block in front of one of the latter is in it too.
struct Region {
    /// Ascending, each with its part of the slot's accesses.
    blocks: Vec<(usize, Range<usize>)>,
    /// Those with something in the slot that is read later.
    read_in: BTreeSet<usize>,
}

struct Code<'a> {
    limits: &'a Limits<'a>,
    blocks: Vec<Range<usize>>,
    succs: Vec<Vec<usize>>,
    /// The blocks in front of each, with the position in `entries` of the way from there.
    preds: Vec<Vec<(usize, Option<usize>)>>,
    live_in: Vec<RegSet>,
    live_after: Vec<RegSet>,
    defs: Vec<RegSet>,
    block_defs: Vec<RegSet>,
    entries: Vec<Entry>,
    /// The registers written on the way, by `entries`.
    entry_defs: Vec<RegSet>,
    /// Room for the holds of one slot after another.
    holds: Holds,
}

/// Rewrites the loads from spill slots in `insts` that a register can stand in for, and returns
/// what else changes.
pub fn read_slots_from_registers(
    insts: &mut [MachInst],
    labels: &BTreeMap<LabelId, usize>,
    limits: &Limits,
) -> Edits {
    let mut edits = Edits::default();
    let leaders = block_leaders(insts, labels);
    let (blocks, succs) = build_cfg(insts, labels, &leaders);
    let Some(mut slots) = find_slots(insts, &blocks, limits.area) else {
        return edits;
    };
    slots.retain(|slot| slot.accesses.iter().any(Access::is_load));
    if slots.is_empty() {
        return edits;
    }
    let mut code = Code::new(insts, blocks, succs, limits);
    slots.sort_by_key(|slot| {
        let loads = slot.accesses.iter().filter(|a| a.is_load());
        -loads.map(|a| limits.weights[a.at]).sum::<i64>()
    });
    for slot in &mut slots {
        let mut entered = BTreeSet::new();
        // Each register takes the loads it can, and another one may have room at the rest.
        while code.hold(slot, insts, &mut edits, &mut entered) {}
        if slot
            .accesses
            .iter()
            .any(|a| matches!(a.what, Move::Copied(_)))
        {
            code.drop_dead_stores(slot, &entered, &mut edits);
        }
    }
    edits
}

impl Access {
    fn is_load(&self) -> bool {
        matches!(self.what, Move::Load(_))
    }

    /// The registers that hold the slot behind this, where `free` are the usable ones that hold
    /// nothing there.
    fn held_after(&self, held: RegSet, defs: RegSet, free: RegSet) -> RegSet {
        match self.what {
            Move::Store(reg) => free.union(RegSet::of(&[reg])),
            Move::Load(reg) => held.difference(defs).union(free).union(RegSet::of(&[reg])),
            Move::Copied(reg) => held.difference(defs).union(RegSet::of(&[reg])),
        }
    }

    /// The registers whose hold is used in front of this, where it is used behind it for those
    /// in `wanted`.
    fn wanted_before(&self, wanted: RegSet) -> RegSet {
        match self.what {
            Move::Store(_) => RegSet::EMPTY,
            Move::Load(_) => self.held,
            Move::Copied(_) => wanted.intersection(self.held),
        }
    }
}

/// The slots every access of which is a whole move, or `None` where the stack pointer moves in a
/// way that leaves the addresses unknown.
fn find_slots(insts: &[MachInst], blocks: &[Range<usize>], area: SpillArea) -> Option<Vec<Slot>> {
    let mut slots: BTreeMap<usize, Slot> = BTreeMap::new();
    let mut unknown: BTreeSet<usize> = BTreeSet::new();
    let cell_of = |addr: &Addr, pushed: i32| -> Option<usize> {
        if addr.base != Some(area.base) || addr.index.is_some() {
            return None;
        }
        let bytes = addr.disp - pushed - area.offset;
        let cell = usize::try_from(bytes.div_euclid(CELL_BYTES as i32)).ok()?;
        (cell < area.cells as usize).then_some(cell)
    };
    for block in blocks {
        let mut pushed = 0;
        for at in block.clone() {
            let inst = &insts[at];
            if let Some((cell, addr)) =
                address(inst).and_then(|addr| Some((cell_of(addr, pushed)?, addr)))
            {
                let whole = (addr.disp - pushed - area.offset) % CELL_BYTES as i32 == 0;
                match slot_move(inst).filter(|_| whole && pushed == 0) {
                    Some((kind, what)) => {
                        let slot = slots.entry(cell).or_insert_with(|| Slot {
                            kind,
                            addr: addr.clone(),
                            accesses: Vec::new(),
                        });
                        if slot.kind != kind {
                            // The wider of the two reaches into the cells behind.
                            unknown.extend(cell..cell + slot.kind.cells().max(kind.cells()));
                        }
                        slot.accesses.push(Access {
                            at,
                            what,
                            held: RegSet::EMPTY,
                            wanted: RegSet::EMPTY,
                        });
                    }
                    // No instruction reads or writes more than 32 bytes.
                    None => unknown.extend(cell..cell + 5),
                }
            }
            if area.base == Reg::RSP {
                pushed += inst.stack_growth()?;
            }
        }
        if pushed != 0 {
            return None;
        }
    }
    let overlaps = |cell: usize, slot: &Slot| {
        let second = cell + 1;
        slot.kind.cells() > 1 && (slots.contains_key(&second) || unknown.contains(&second))
    };
    let mut also: BTreeSet<usize> = BTreeSet::new();
    for (&cell, slot) in &slots {
        if overlaps(cell, slot) {
            also.extend([cell, cell + 1]);
        }
    }
    unknown.extend(also);
    slots.retain(|cell, _| !unknown.contains(cell));
    Some(slots.into_values().collect())
}

/// The address `inst` reads or writes at.
fn address(inst: &MachInst) -> Option<&Addr> {
    match inst {
        MachInst::PushM { addr } | MachInst::Lea { addr, .. } => Some(addr),
        _ => inst.mem_load_addr().or_else(|| inst.mem_store_addr()),
    }
}

/// How `inst` moves a whole slot, if that is what it does.
fn slot_move(inst: &MachInst) -> Option<(Kind, Move)> {
    let (kind, reg, loads) = match inst {
        MachInst::MovRM {
            size: OpSize::S64,
            dst,
            ..
        } => (Kind::Word, dst, true),
        MachInst::MovMR {
            size: OpSize::S64,
            src,
            ..
        } => (Kind::Word, src, false),
        MachInst::MovsdRM { dst, .. } => (Kind::Double, dst, true),
        MachInst::MovsdMR { src, .. } => (Kind::Double, src, false),
        MachInst::MovdquRM { dst, .. } => (Kind::Vector, dst, true),
        MachInst::MovdquMR { src, .. } => (Kind::Vector, src, false),
        _ => return None,
    };
    let Operand::Reg(reg) = *reg else { return None };
    Some((
        kind,
        if loads {
            Move::Load(reg)
        } else {
            Move::Store(reg)
        },
    ))
}

impl<'a> Code<'a> {
    fn new(
        insts: &[MachInst],
        blocks: Vec<Range<usize>>,
        succs: Vec<Vec<usize>>,
        limits: &'a Limits<'a>,
    ) -> Self {
        let live_out = live_out_sets(insts, &blocks, &succs, &BTreeSet::new(), limits.exit);
        let mut preds = vec![Vec::new(); blocks.len()];
        for (block, succs) in succs.iter().enumerate() {
            for &succ in succs {
                preds[succ].push(block);
            }
        }
        let defs: Vec<RegSet> = insts
            .iter()
            .map(|inst| inst.defs().into_iter().collect())
            .collect();
        let mut live_after = vec![RegSet::EMPTY; insts.len()];
        let mut live_in = Vec::with_capacity(blocks.len());
        for (block, live_out) in blocks.iter().zip(&live_out) {
            let mut live = *live_out;
            for at in block.clone().rev() {
                live_after[at] = live;
                live = live.difference(defs[at]);
                live.extend(insts[at].uses());
            }
            live_in.push(live);
        }
        let block_defs = blocks
            .iter()
            .map(|block| union(&defs[block.clone()]))
            .collect();
        let entries = find_entries(insts, &blocks, &succs, &preds);
        let entry_at: BTreeMap<(usize, usize), usize> = (entries.iter().enumerate())
            .map(|(i, entry)| ((entry.from, entry.to), i))
            .collect();
        let preds = (preds.into_iter().enumerate())
            .map(|(block, preds)| {
                let preds = preds.into_iter();
                preds
                    .map(|pred| (pred, entry_at.get(&(pred, block)).copied()))
                    .collect()
            })
            .collect();
        let none = || vec![RegSet::EMPTY; blocks.len()];
        Code {
            entry_defs: vec![RegSet::EMPTY; entries.len()],
            holds: Holds {
                held_in: none(),
                held_out: none(),
                wanted_in: none(),
            },
            limits,
            blocks,
            succs,
            preds,
            live_in,
            live_after,
            defs,
            block_defs,
            entries,
        }
    }

    /// Finds the blocks that matter to the slot, where it is also read at the end of those in
    /// `entered`.
    fn region(&self, slot: &Slot, entered: &BTreeSet<usize>) -> Region {
        let mut spans: BTreeMap<usize, Range<usize>> = BTreeMap::new();
        for (i, access) in slot.accesses.iter().enumerate() {
            let block = self.blocks.partition_point(|block| block.end <= access.at);
            spans.entry(block).or_insert(i..i).end = i + 1;
        }
        // Whether the block reads what is in the slot in front of it, or writes over it.
        let reads_first = |block: usize| {
            let mut accesses = slot.accesses[spans.get(&block)?.clone()].iter();
            accesses.find_map(|access| match access.what {
                Move::Load(_) => Some(true),
                Move::Store(_) => Some(false),
                Move::Copied(_) => None,
            })
        };
        let of_loads = spans.keys().copied();
        let mut left: Vec<usize> = of_loads
            .filter(|&block| reads_first(block) == Some(true))
            .collect();
        left.extend((entered.iter().copied()).filter(|&block| reads_first(block).is_none()));
        let mut read_in: BTreeSet<usize> = left.iter().copied().collect();
        while let Some(block) = left.pop() {
            for &(pred, _) in &self.preds[block] {
                if reads_first(pred) != Some(false) && read_in.insert(pred) {
                    left.push(pred);
                }
            }
        }
        for &block in &read_in {
            spans.entry(block).or_insert(0..0);
        }
        Region {
            blocks: spans.into_iter().collect(),
            read_in,
        }
    }

    /// The registers of `kind` that may take a value where those in `live` are taken.
    fn free(&self, kind: Kind, live: RegSet) -> RegSet {
        self.limits.usable.of_class(kind.class()).difference(live)
    }

    /// The registers that hold the slot in front of a block, where `held_out` hold it behind each
    /// block. One loaded on the way in counts: into a loop any that is free there, and elsewhere
    /// one of `joined`.
    fn held_in(&self, kind: Kind, block: usize, held_out: &[RegSet], joined: RegSet) -> RegSet {
        if block == 0 {
            return RegSet::EMPTY;
        }
        // Everything holds where control never gets.
        let mut held = RegSet::ALL;
        for &(pred, entry) in &self.preds[block] {
            let mut from = held_out[pred];
            if let Some(entry) = entry {
                let mut loaded = self.free(kind, self.live_in[block]);
                if !self.entries[entry].into_loop {
                    loaded = loaded.intersection(joined);
                }
                from = from.difference(self.entry_defs[entry]).union(loaded);
            }
            held = held.intersection(from);
        }
        held
    }

    /// How often the way `entry` is taken, as a guess.
    fn entry_weight(&self, entry: &Entry) -> i64 {
        let weights = self.limits.weights;
        weights[self.blocks[entry.from].end - 1].min(weights[self.blocks[entry.to].start])
    }

    /// Takes out of `joined`, by block, each register that too few of the ways in bring the slot
    /// in for the others to load it, and marks the block `stale`. Returns whether there was one.
    fn leave_apart(
        &self,
        region: &Region,
        holds: &Holds,
        joined: &mut BTreeMap<usize, RegSet>,
        stale: &mut BTreeSet<usize>,
    ) -> bool {
        /// How many loads are added at most for each way that needs none.
        const LOADS: i64 = 2;
        let mut left = false;
        for &block in &region.read_in {
            let preds = &self.preds[block];
            let Some(joined) = joined.get_mut(&block) else {
                continue;
            };
            let asked = holds.held_in[block].intersection(*joined);
            if preds.len() < 2 || asked == RegSet::EMPTY {
                continue;
            }
            for reg in asked.iter() {
                let (mut brought, mut loaded) = (0, 0);
                for &(pred, entry) in preds {
                    let Some(entry) = entry.map(|entry| &self.entries[entry]) else {
                        brought += self.limits.weights[self.blocks[pred].end - 1];
                        continue;
                    };
                    if holds.held_out[pred].contains(reg) {
                        brought += self.entry_weight(entry);
                    } else if !entry.into_loop {
                        loaded += self.entry_weight(entry);
                    }
                }
                if loaded > LOADS * brought {
                    joined.remove(reg);
                    stale.insert(block);
                    left = true;
                }
            }
        }
        left
    }

    /// Finds which registers hold the slot, and where one is used in place of it.
    fn find_holds(&self, slot: &mut Slot, region: &Region, holds: &mut Holds) {
        let all = self.limits.usable.of_class(slot.kind.class());
        for &(block, _) in &region.blocks {
            holds.held_in[block] = RegSet::EMPTY;
            holds.held_out[block] = RegSet::ALL;
        }
        let mut joined: BTreeMap<usize, RegSet> = region
            .read_in
            .iter()
            .filter(|&&block| self.preds[block].len() > 1)
            .map(|&block| (block, all))
            .collect();
        // The blocks with something new in front of them.
        let mut stale: BTreeSet<usize> = region.blocks.iter().map(|&(block, _)| block).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (block, span) in &region.blocks {
                let block = *block;
                if !stale.remove(&block) {
                    continue;
                }
                let mut held = RegSet::EMPTY;
                if region.read_in.contains(&block) {
                    let joined = joined.get(&block).copied().unwrap_or(all);
                    held = self.held_in(slot.kind, block, &holds.held_out, joined);
                }
                holds.held_in[block] = held;
                if span.is_empty() {
                    held = held.difference(self.block_defs[block]);
                } else {
                    let mut at = self.blocks[block].start;
                    for access in &mut slot.accesses[span.clone()] {
                        held = held.difference(union(&self.defs[at..access.at]));
                        access.held = held;
                        let free = self.free(slot.kind, self.live_after[access.at]);
                        held = access.held_after(held, self.defs[access.at], free);
                        at = access.at + 1;
                    }
                    held = held.difference(union(&self.defs[at..self.blocks[block].end]));
                }
                if held != holds.held_out[block] {
                    changed = true;
                    holds.held_out[block] = held;
                    let succs = self.succs[block].iter();
                    stale.extend(succs.filter(|&succ| region.read_in.contains(succ)));
                }
            }
            if !changed {
                changed = self.leave_apart(region, holds, &mut joined, &mut stale);
            }
        }
        // Only registers this may write are worth asking about.
        for access in &mut slot.accesses {
            access.held = access.held.intersection(all);
        }
        changed = true;
        while changed {
            changed = false;
            for (block, span) in region.blocks.iter().rev() {
                let succs = self.succs[*block].iter();
                let mut wanted = succs
                    .fold(RegSet::EMPTY, |set, &succ| set.union(holds.wanted_in[succ]))
                    .intersection(holds.held_out[*block]);
                for access in slot.accesses[span.clone()].iter_mut().rev() {
                    access.wanted = wanted;
                    wanted = access.wanted_before(wanted);
                }
                changed |= wanted != holds.wanted_in[*block];
                holds.wanted_in[*block] = wanted;
            }
        }
    }

    /// The ways into the blocks of the region, by their position in `entries`.
    fn entries_into<'r>(&'r self, region: &'r Region) -> impl Iterator<Item = usize> + 'r {
        let blocks = region.read_in.iter();
        blocks.flat_map(|&block| self.preds[block].iter().filter_map(|&(_, entry)| entry))
    }

    /// Reads the slot from the one register that spares the most, if one does.
    fn hold(
        &mut self,
        slot: &mut Slot,
        insts: &mut [MachInst],
        edits: &mut Edits,
        entered: &mut BTreeSet<usize>,
    ) -> bool {
        if !slot.accesses.iter().any(Access::is_load) {
            return false;
        }
        let region = self.region(slot, &BTreeSet::new());
        let mut holds = std::mem::take(&mut self.holds);
        self.find_holds(slot, &region, &mut holds);
        let reg = self.best(slot, &region, &holds);
        if let Some(reg) = reg {
            self.claim(slot, &region, &holds, reg);
            self.rewrite(slot, &region, &holds, reg, insts, edits, entered);
        }
        for &(block, _) in &region.blocks {
            holds.wanted_in[block] = RegSet::EMPTY;
        }
        self.holds = holds;
        reg.is_some()
    }

    /// The register that spares the most, if one does.
    fn best(&self, slot: &Slot, region: &Region, holds: &Holds) -> Option<Reg> {
        let candidates = self.limits.usable.of_class(slot.kind.class());
        let gains = candidates
            .iter()
            .map(|reg| (self.gain(slot, region, holds, reg), reg));
        let best = gains.max_by_key(|&(gain, reg)| (gain, Reverse(reg)));
        best.filter(|&(gain, _)| gain > 0).map(|(_, reg)| reg)
    }

    /// Puts `reg` in place of the slot wherever it holds it.
    #[expect(
        clippy::too_many_arguments,
        reason = "what `hold` found and what it changes"
    )]
    fn rewrite(
        &mut self,
        slot: &mut Slot,
        region: &Region,
        holds: &Holds,
        reg: Reg,
        insts: &mut [MachInst],
        edits: &mut Edits,
        entered: &mut BTreeSet<usize>,
    ) {
        let of_block = region.blocks.iter();
        let of_access = of_block.flat_map(|(block, span)| span.clone().map(move |i| (*block, i)));
        for (block, i) in of_access {
            let access = &mut slot.accesses[i];
            let at = access.at;
            match access.what {
                Move::Load(dst) if access.held.contains(reg) => {
                    if dst == reg {
                        edits.removed.insert(at);
                    } else {
                        insts[at] = slot.kind.copy(dst, reg);
                    }
                    access.what = Move::Copied(dst);
                }
                Move::Load(other) | Move::Store(other)
                    if other != reg && access.wanted.contains(reg) =>
                {
                    let copy = slot.kind.copy(reg, other);
                    // In front of a load on the way out of the block, which may write `other`.
                    edits.after.entry(at).or_default().insert(0, copy);
                    self.defs[at].extend([reg]);
                    self.block_defs[block].extend([reg]);
                }
                _ => {}
            }
        }
        let needed: Vec<usize> = (self.entries_into(region))
            .filter(|&i| needs_load(holds, &self.entries[i], reg))
            .collect();
        for i in needed {
            let entry = &self.entries[i];
            if !entry.into_loop {
                trace::fired("slot-loaded-at-join");
            }
            let last = self.blocks[entry.from].end - 1;
            let load = slot.kind.load(reg, slot.addr.clone());
            let place = if entry.jumps {
                &mut edits.before
            } else {
                &mut edits.after
            };
            place.entry(last).or_default().push(load);
            self.entry_defs[i].extend([reg]);
            entered.insert(entry.from);
        }
    }

    /// What reading the slot from `reg` spares, in tenths of an instruction.
    fn gain(&self, slot: &Slot, region: &Region, holds: &Holds, reg: Reg) -> i64 {
        const LOAD: i64 = 10;
        /// A copy takes a place among the instructions and no unit.
        const COPY: i64 = 3;
        let accesses = slot.accesses.iter().map(|access| {
            let gain = match access.what {
                Move::Load(dst) if access.held.contains(reg) => {
                    LOAD - if dst == reg { 0 } else { COPY }
                }
                Move::Load(other) | Move::Store(other)
                    if other != reg && access.wanted.contains(reg) =>
                {
                    -COPY
                }
                _ => 0,
            };
            gain * self.limits.weights[access.at]
        });
        let entries = self.entries_into(region).map(|entry| {
            let entry = &self.entries[entry];
            let loads = i64::from(needs_load(holds, entry, reg));
            -LOAD * loads * self.entry_weight(entry)
        });
        accesses.sum::<i64>() + entries.sum::<i64>()
    }

    /// Marks `reg` as live wherever its hold on the slot is used later.
    fn claim(&mut self, slot: &Slot, region: &Region, holds: &Holds, reg: Reg) {
        for (block, span) in &region.blocks {
            let block = *block;
            let mut accesses = slot.accesses[span.clone()].iter().peekable();
            let mut wanted = holds.wanted_in[block].contains(reg);
            if wanted {
                self.live_in[block].extend([reg]);
            }
            for at in self.blocks[block].clone() {
                if let Some(access) = accesses.next_if(|access| access.at == at) {
                    wanted = access.wanted.contains(reg);
                }
                if wanted {
                    self.live_after[at].extend([reg]);
                }
            }
        }
        let into = self.entries_into(region).map(|entry| &self.entries[entry]);
        let ends: Vec<usize> = into
            .filter(|entry| entry.jumps && needs_load(holds, entry, reg))
            .map(|entry| self.blocks[entry.from].end - 1)
            .collect();
        for at in ends {
            self.live_after[at].extend([reg]);
        }
    }

    /// Removes the stores to the slot that no load reads any more. `entered` are the blocks at
    /// whose end the slot is loaded.
    fn drop_dead_stores(&self, slot: &Slot, entered: &BTreeSet<usize>, edits: &mut Edits) {
        let region = self.region(slot, entered);
        for (block, span) in &region.blocks {
            let mut succs = self.succs[*block].iter();
            let mut read =
                entered.contains(block) || succs.any(|succ| region.read_in.contains(succ));
            for access in slot.accesses[span.clone()].iter().rev() {
                match access.what {
                    Move::Load(_) => read = true,
                    Move::Copied(_) => {}
                    Move::Store(_) => {
                        if !read {
                            edits.removed.insert(access.at);
                        }
                        read = false;
                    }
                }
            }
        }
    }
}

/// Whether the slot has to be loaded into `reg` on the way in.
fn needs_load(holds: &Holds, entry: &Entry, reg: Reg) -> bool {
    holds.wanted_in[entry.to].contains(reg)
        && holds.held_in[entry.to].contains(reg)
        && !holds.held_out[entry.from].contains(reg)
}

fn union(sets: &[RegSet]) -> RegSet {
    sets.iter().fold(RegSet::EMPTY, |all, &set| all.union(set))
}

/// The ways into each block that has several where an instruction can be put that runs on no
/// other way.
///
/// A loop's header is a block that some later one jumps back to. That finds more than loops, and
/// an extra load is right anywhere: only its price depends on the guess.
fn find_entries(
    insts: &[MachInst],
    blocks: &[Range<usize>],
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
) -> Vec<Entry> {
    let mut entries = Vec::new();
    for (to, from) in preds.iter().enumerate().filter(|(_, from)| from.len() > 1) {
        let is_header = from.iter().any(|&pred| pred >= to);
        for &from in from {
            let Some(last) = blocks[from].clone().last() else {
                continue;
            };
            let jumps = matches!(insts[last], MachInst::Jmp { .. });
            let falls = from + 1 == to
                && !matches!(
                    insts[last],
                    MachInst::Jmp { .. } | MachInst::TableJmp { .. }
                );
            // Both ways of a conditional jump may lead to the block.
            let once = succs[from].iter().filter(|&&succ| succ == to).count() == 1;
            if once && (jumps || falls) {
                entries.push(Entry {
                    from,
                    to,
                    jumps,
                    into_loop: is_header && from < to,
                });
            }
        }
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::condcode::CondCode;

    const SLOTS: SpillArea = SpillArea {
        base: Reg::RSP,
        offset: 0,
        cells: 2,
    };

    fn slot(cell: i32) -> Addr {
        Addr {
            base: Some(Reg::RSP),
            index: None,
            scale: 1,
            disp: 8 * cell,
        }
    }

    fn load(dst: Reg, cell: i32) -> MachInst {
        Kind::Word.load(dst, slot(cell))
    }

    fn store(cell: i32, src: Reg) -> MachInst {
        MachInst::MovMR {
            size: OpSize::S64,
            addr: slot(cell),
            src: Operand::Reg(src),
        }
    }

    fn add(dst: Reg, src: Reg) -> MachInst {
        MachInst::AddRR {
            size: OpSize::S64,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        }
    }

    /// A block that ends in a store and falls into a loop gets a load of another slot and a copy
    /// of what it stored. The load may write the register the copy reads.
    #[test]
    fn a_stored_value_is_copied_before_a_load_takes_its_register() {
        let header = 0;
        let mut insts = vec![
            store(0, Reg::RDI),
            add(Reg::RDX, Reg::RSI),
            store(1, Reg::RAX),
            load(Reg::RCX, 0),
            add(Reg::RDX, Reg::RCX),
            load(Reg::RCX, 1),
            add(Reg::RDX, Reg::RCX),
            MachInst::Jcc {
                cc: CondCode::Ne,
                target: header,
            },
            MachInst::Ret,
        ];
        let labels = BTreeMap::from([(header, 3)]);
        let weights = [1, 1, 1, 8, 8, 8, 8, 8, 1];
        let limits = Limits {
            area: SLOTS,
            usable: RegSet::of(&[Reg::RAX, Reg::RSI]),
            exit: Exit::returning(Reg::RDX),
            weights: &weights,
        };
        let edits = read_slots_from_registers(&mut insts, &labels, &limits);
        let behind = &edits.after[&2];
        let writes = |inst: &MachInst| inst.defs().contains(&Reg::RAX);
        let reads = |inst: &MachInst| inst.uses().contains(&Reg::RAX);
        let copy = behind.iter().position(reads);
        let taken = behind.iter().position(writes);
        assert!(
            copy.is_some() && taken.is_some() && copy < taken,
            "{behind:?}"
        );
    }

    /// A vector put together from two words is loaded whole. Both stores stay, though the only
    /// load of the second word alone reads it from a register.
    #[test]
    fn a_word_that_a_vector_load_covers_stays_stored() {
        let mut insts = vec![
            store(0, Reg::RDI),
            store(1, Reg::RSI),
            load(Reg::RCX, 1),
            Kind::Vector.load(Reg::XMM0, slot(0)),
            MachInst::Ret,
        ];
        let limits = Limits {
            area: SLOTS,
            usable: RegSet::of(&[Reg::RSI, Reg::RCX]),
            exit: Exit::returning(Reg::RCX),
            weights: &[1; 5],
        };
        let edits = read_slots_from_registers(&mut insts, &BTreeMap::new(), &limits);
        assert_eq!(edits.removed, BTreeSet::new());
        assert_eq!(insts[2], load(Reg::RCX, 1));
    }
}
