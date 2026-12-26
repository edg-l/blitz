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

/// The way from the end of a block into a loop header behind it.
#[derive(Clone, Copy)]
struct Entry {
    from: usize,
    header: usize,
    /// Whether the jump at the end of `from` is what takes it.
    jumps: bool,
}

/// Which registers hold one slot at each block's borders, and whose hold is used.
struct Holds {
    held_in: Vec<RegSet>,
    held_out: Vec<RegSet>,
    wanted_in: Vec<RegSet>,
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
    /// The registers written on the way into a header, by `entries`.
    entry_defs: Vec<RegSet>,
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
                            unknown.insert(cell);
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
        let entries = loop_entries(insts, &blocks, &succs, &preds);
        let entry_at: BTreeMap<(usize, usize), usize> = (entries.iter().enumerate())
            .map(|(i, entry)| ((entry.from, entry.header), i))
            .collect();
        let preds = (preds.into_iter().enumerate())
            .map(|(block, preds)| {
                let preds = preds.into_iter();
                preds
                    .map(|pred| (pred, entry_at.get(&(pred, block)).copied()))
                    .collect()
            })
            .collect();
        Code {
            entry_defs: vec![RegSet::EMPTY; entries.len()],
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

    /// The registers of `kind` that may take a value where those in `live` are taken.
    fn free(&self, kind: Kind, live: RegSet) -> RegSet {
        self.limits.usable.of_class(kind.class()).difference(live)
    }

    /// The registers that hold the slot in front of a block, where `held_out` hold it behind each
    /// block. One loaded on the way into a loop counts.
    fn held_in(&self, kind: Kind, block: usize, held_out: &[RegSet]) -> RegSet {
        if block == 0 || self.preds[block].is_empty() {
            return RegSet::EMPTY;
        }
        let mut held = RegSet::ALL;
        for &(pred, entry) in &self.preds[block] {
            let mut from = held_out[pred];
            if let Some(entry) = entry {
                from = from
                    .difference(self.entry_defs[entry])
                    .union(self.free(kind, self.live_in[block]));
            }
            held = held.intersection(from);
        }
        held
    }

    /// Finds which registers hold the slot, and where one is used in place of it.
    fn holds(&self, slot: &mut Slot) -> Holds {
        let blocks = self.blocks.len();
        // The accesses of each block.
        let mut spans = Vec::with_capacity(blocks);
        let mut next = 0;
        for block in &self.blocks {
            let first = next;
            while next < slot.accesses.len() && slot.accesses[next].at < block.end {
                next += 1;
            }
            spans.push(first..next);
        }
        let all = self.limits.usable.of_class(slot.kind.class());
        let mut held_in = vec![RegSet::EMPTY; blocks];
        let mut held_out = vec![RegSet::ALL; blocks];
        let mut changed = true;
        while changed {
            changed = false;
            for block in 0..blocks {
                let mut held = self.held_in(slot.kind, block, &held_out);
                held_in[block] = held;
                if spans[block].is_empty() {
                    held = held.difference(self.block_defs[block]);
                } else {
                    let mut at = self.blocks[block].start;
                    for access in &mut slot.accesses[spans[block].clone()] {
                        held = held.difference(union(&self.defs[at..access.at]));
                        access.held = held;
                        let free = self.free(slot.kind, self.live_after[access.at]);
                        held = access.held_after(held, self.defs[access.at], free);
                        at = access.at + 1;
                    }
                    held = held.difference(union(&self.defs[at..self.blocks[block].end]));
                }
                changed |= held != held_out[block];
                held_out[block] = held;
            }
        }
        // Only registers this may write are worth asking about.
        for access in &mut slot.accesses {
            access.held = access.held.intersection(all);
        }
        let mut wanted_in = vec![RegSet::EMPTY; blocks];
        changed = true;
        while changed {
            changed = false;
            for block in (0..blocks).rev() {
                let succs = self.succs[block].iter();
                let mut wanted = succs
                    .fold(RegSet::EMPTY, |set, &succ| set.union(wanted_in[succ]))
                    .intersection(held_out[block]);
                for access in slot.accesses[spans[block].clone()].iter_mut().rev() {
                    access.wanted = wanted;
                    wanted = access.wanted_before(wanted);
                }
                changed |= wanted != wanted_in[block];
                wanted_in[block] = wanted;
            }
        }
        Holds {
            held_in,
            held_out,
            wanted_in,
        }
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
        let holds = self.holds(slot);
        let candidates = self.limits.usable.of_class(slot.kind.class());
        let gains = candidates
            .iter()
            .map(|reg| (self.gain(slot, &holds, reg), reg));
        let best = gains.max_by_key(|&(gain, reg)| (gain, Reverse(reg)));
        let Some((1.., reg)) = best else {
            return false;
        };
        self.claim(slot, &holds, reg);
        for access in &mut slot.accesses {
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
                    edits.after.entry(at).or_default().push(copy);
                    self.defs[at].extend([reg]);
                }
                _ => {}
            }
        }
        for (i, entry) in self.entries.iter().enumerate() {
            if !needs_load(&holds, entry, reg) {
                continue;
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
        for (block, range) in self.blocks.iter().enumerate() {
            self.block_defs[block] = union(&self.defs[range.clone()]);
        }
        true
    }

    /// What reading the slot from `reg` spares, in tenths of an instruction.
    fn gain(&self, slot: &Slot, holds: &Holds, reg: Reg) -> i64 {
        const LOAD: i64 = 10;
        /// A copy takes a place among the instructions and no unit.
        const COPY: i64 = 3;
        let weights = self.limits.weights;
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
            gain * weights[access.at]
        });
        let entries = self.entries.iter().map(|entry| {
            let weight = weights[self.blocks[entry.from].end - 1]
                .min(weights[self.blocks[entry.header].start]);
            let loads = i64::from(needs_load(holds, entry, reg));
            -LOAD * loads * weight
        });
        accesses.sum::<i64>() + entries.sum::<i64>()
    }

    /// Marks `reg` as live wherever its hold on the slot is used later.
    fn claim(&mut self, slot: &Slot, holds: &Holds, reg: Reg) {
        let mut accesses = slot.accesses.iter().peekable();
        for (block, range) in self.blocks.iter().enumerate() {
            let mut wanted = holds.wanted_in[block].contains(reg);
            if wanted {
                self.live_in[block].extend([reg]);
            }
            for at in range.clone() {
                if let Some(access) = accesses.next_if(|access| access.at == at) {
                    wanted = access.wanted.contains(reg);
                }
                if wanted {
                    self.live_after[at].extend([reg]);
                }
            }
        }
        for entry in &self.entries {
            if entry.jumps && needs_load(holds, entry, reg) {
                self.live_after[self.blocks[entry.from].end - 1].extend([reg]);
            }
        }
    }

    /// Removes the stores to the slot that no load reads any more. `entered` are the blocks at
    /// whose end the slot is loaded.
    fn drop_dead_stores(&self, slot: &Slot, entered: &BTreeSet<usize>, edits: &mut Edits) {
        let blocks = self.blocks.len();
        let mut spans: Vec<&[Access]> = Vec::with_capacity(blocks);
        let mut rest = slot.accesses.as_slice();
        for block in &self.blocks {
            let (here, behind) = rest.split_at(rest.partition_point(|a| a.at < block.end));
            spans.push(here);
            rest = behind;
        }
        let mut read_in = vec![false; blocks];
        let mut changed = true;
        while changed {
            changed = false;
            for block in (0..blocks).rev() {
                let mut read =
                    entered.contains(&block) || self.succs[block].iter().any(|&succ| read_in[succ]);
                for access in spans[block].iter().rev() {
                    match access.what {
                        Move::Load(_) => read = true,
                        Move::Copied(_) => {}
                        Move::Store(_) => read = false,
                    }
                }
                changed |= read != read_in[block];
                read_in[block] = read;
            }
        }
        for block in 0..blocks {
            let mut read =
                entered.contains(&block) || self.succs[block].iter().any(|&succ| read_in[succ]);
            for access in spans[block].iter().rev() {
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
    holds.wanted_in[entry.header].contains(reg)
        && holds.held_in[entry.header].contains(reg)
        && !holds.held_out[entry.from].contains(reg)
}

fn union(sets: &[RegSet]) -> RegSet {
    sets.iter().fold(RegSet::EMPTY, |all, &set| all.union(set))
}

/// The ways into each loop where an instruction can be put that runs on no other way.
///
/// A header is a block that some later one jumps back to. That finds more than loops, and
/// an extra load is right anywhere: only its price depends on the guess.
fn loop_entries(
    insts: &[MachInst],
    blocks: &[Range<usize>],
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
) -> Vec<Entry> {
    let mut entries = Vec::new();
    for (header, from) in preds.iter().enumerate() {
        if !from.iter().any(|&pred| pred >= header) {
            continue;
        }
        for &from in from.iter().filter(|&&pred| pred < header) {
            let Some(last) = blocks[from].clone().last() else {
                continue;
            };
            let jumps = matches!(insts[last], MachInst::Jmp { .. });
            let falls = from + 1 == header
                && !matches!(
                    insts[last],
                    MachInst::Jmp { .. } | MachInst::TableJmp { .. }
                );
            // Both ways of a conditional jump may lead to the header.
            let once = succs[from].iter().filter(|&&succ| succ == header).count() == 1;
            if once && (jumps || falls) {
                entries.push(Entry {
                    from,
                    header,
                    jumps,
                });
            }
        }
    }
    entries
}
