//! The order of one block's instructions, decided from its last one backwards.
//!
//! Loads, stores and calls are nodes like any other, held in program order among
//! themselves. So one decision settles where a value is computed and on which side of an
//! access, and it can be made by what matters: how many registers are held at that point.
//!
//! Going backwards, placing an instruction frees the registers of its results, since
//! nothing before it needs them, and starts holding those of its operands. An
//! instruction is placed late when the expression it heads holds no more than it frees.
//! That one rule keeps a sum next to its products, puts a value only a later block reads
//! after the calls it would have to survive, and leaves a loop's counter to step after
//! its last reader.
//!
//! The rule does not see the multiplier. In a long block of sums of products it puts off every
//! sum, since each would start holding its inputs. What combines the sums ends up behind all of
//! them, where the multiplier has nothing to do. So where multiplications pile up, the block is
//! also ordered as it came in, and the order that is through sooner is taken ([`through`]).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::effectful::EffectfulOp;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};
use crate::schedule::scheduler::ScheduledInst;
use crate::stress::mix;
use crate::trace;

use super::flags_remat::writes_flags;
use super::late_reads::LateReads;
use super::order::BlockGroups;
use super::traps;

/// One block, as the order is decided from it.
pub(super) struct Block<'a> {
    /// Its instructions, definitions first.
    pub(super) insts: &'a [ScheduledInst],
    /// Its loads, stores and calls, without the terminator.
    pub(super) effectful: &'a [EffectfulOp],
    /// The effectful op that writes each result, by its position.
    pub(super) result_of: &'a BTreeMap<VReg, usize>,
    /// Each parameter an edge out of the block writes, with the value written.
    pub(super) overwritten: &'a [(VReg, VReg)],
    pub(super) branch_cond: Option<VReg>,
    /// The values held in EFLAGS and in no register.
    pub(super) flags: &'a BTreeSet<VReg>,
}

/// What decides between units that could go next.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    /// The registers held.
    Held,
    /// The order the block came in.
    AsGiven,
}

/// How many instructions go in per cycle. Zen 4 takes six, and on products and sums five go in.
const PER_CYCLE: usize = 5;

/// How many multiplications can wait for the multiplier before nothing else goes in.
const WAITING: usize = 6;

/// When the last instruction of a block goes in, in units of `1 / PER_CYCLE` cycles, and whether
/// multiplications piled up on the way. `multiplies` says of each instruction if it is one.
///
/// One multiplication starts per cycle. The two constants are fitted to seven versions of a
/// product of ten-digit numbers on Zen 4, whose times they give within 3%.
fn through(multiplies: impl Iterator<Item = bool>) -> (usize, bool) {
    let (mut now, mut free, mut piled_up) = (0, 0, false);
    for multiplies in multiplies {
        now += 1;
        if multiplies {
            let start = now.max(free);
            free = start + PER_CYCLE;
            let earliest = start.saturating_sub(WAITING * PER_CYCLE);
            piled_up |= earliest > now;
            now = now.max(earliest);
        }
    }
    (now.max(free), piled_up)
}

/// What is placed as one: an instruction with its projections, or an effectful op with
/// its results. Nothing may come between a division and its projections, which read
/// registers no VReg stands for.
#[derive(Default)]
struct Unit {
    /// Positions in the block, in the order they are emitted.
    insts: Vec<usize>,
    /// The position of its effectful op.
    effect: Option<usize>,
    reads: BTreeSet<VReg>,
    defs: BTreeSet<VReg>,
    writes_flags: bool,
    preds: BTreeSet<usize>,
    succs: BTreeSet<usize>,
}

/// How soon a unit is placed, the smallest first. Placed sooner is emitted later.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Turn {
    /// The compare whose flags what was just placed reads.
    WantedFlags,
    /// Its expression holds no more registers than its results free.
    Frees,
    StoreOrCall,
    /// A load holds its result for as long as it is early.
    Load,
    Holds,
}

/// Orders `block`, and gives the number of effectful ops before each instruction.
pub(super) fn order(block: &Block) -> (Vec<ScheduledInst>, BlockGroups) {
    let mut units = Units::of(block);
    units.read_before_overwritten(block);
    let mut order = Placement::new(block, &units, Policy::Held).run();
    let (time, piled_up) = through(units.multiplies(block, &order));
    if piled_up {
        let given = Placement::new(block, &units, Policy::AsGiven).run();
        let (as_given, _) = through(units.multiplies(block, &given));
        if trace::is_enabled("sched") {
            tracing::debug!(
                target: "blitz::sched",
                "{} instructions through in {}, as given in {} cycles",
                block.insts.len(),
                time / PER_CYCLE,
                as_given / PER_CYCLE,
            );
        }
        // The times are good to 3%.
        if as_given * 20 < time * 19 {
            trace::fired("order-as-given");
            order = given;
        }
    }

    let mut groups = BlockGroups::new();
    let mut out = Vec::with_capacity(block.insts.len());
    // A parameter is in its register when the block starts.
    for inst in block.insts.iter().filter(|i| is_marker(&i.op)) {
        groups.insert(inst.dst, 0);
        out.push(inst.clone());
    }
    let mut group = 0;
    for unit in order.into_iter().rev().map(|u| &units.all[u]) {
        group += usize::from(unit.effect.is_some());
        for &i in &unit.insts {
            groups.insert(block.insts[i].dst, group);
            out.push(block.insts[i].clone());
        }
    }
    assert_eq!(
        out.len(),
        block.insts.len(),
        "the block's dependences have a cycle"
    );
    (out, groups)
}

fn is_marker(op: &Op) -> bool {
    matches!(op, Op::Pure(PureOp::Param(..) | PureOp::BlockParam(..)))
}

/// Whether this comes last in its unit: a pair's value, whose copy ends the pair where its
/// flags are no instruction, and a call's second result, which the call leaves behind.
fn follows(op: &Op) -> bool {
    matches!(
        op,
        Op::Pure(PureOp::Proj0) | Op::Pseudo(PseudoOp::SecondResult(..))
    )
}

struct Units {
    all: Vec<Unit>,
    /// The unit that defines each VReg of the block.
    of: BTreeMap<VReg, usize>,
}

impl Units {
    /// The units of `block`, each after what it reads and each effectful op after the
    /// one before it.
    fn of(block: &Block) -> Self {
        let mut units = Self {
            all: Vec::new(),
            of: BTreeMap::new(),
        };
        for (k, op) in block.effectful.iter().enumerate() {
            let reads = op.reads();
            units.all.push(Unit {
                effect: Some(k),
                reads: reads.iter().flat_map(|o| o.role_vregs()).collect(),
                writes_flags: matches!(op, EffectfulOp::Call { .. } | EffectfulOp::Sync { .. }),
                ..Unit::default()
            });
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if !is_marker(&inst.op) {
                units.add(block, i, inst);
            }
        }
        units.read_folded_addresses(block);
        for unit in &mut units.all {
            unit.insts
                .sort_by_key(|&i| (follows(&block.insts[i].op), i));
        }
        for u in 0..units.all.len() {
            let unit = &units.all[u];
            let defined = unit.reads.iter().filter_map(|r| units.of.get(r).copied());
            let mut preds: BTreeSet<usize> = defined.filter(|&p| p != u).collect();
            // An effectful op's unit has the op's own position.
            preds.extend(unit.effect.and_then(|k| k.checked_sub(1)));
            for p in preds {
                units.before(p, u);
            }
        }
        units.trap_after_calls(block);
        units
    }

    /// Whether each instruction of the block is a multiplication, for units placed in `order`, the
    /// last one first.
    fn multiplies<'a>(
        &'a self,
        block: &'a Block,
        order: &'a [usize],
    ) -> impl Iterator<Item = bool> + 'a {
        order.iter().rev().flat_map(|&u| {
            let unit = &self.all[u];
            let access = unit.effect.map(|_| false);
            let ops = unit.insts.iter().map(|&i| &block.insts[i].op);
            access.into_iter().chain(ops.filter_map(|op| match op {
                Op::Mach(MachOp::X86Imul3 | MachOp::X86ImulI(_) | MachOp::X86MulWide { .. }) => {
                    Some(true)
                }
                Op::Mach(MachOp::X86Trunc { .. }) => None,
                Op::Mach(_) | Op::Pure(PureOp::Addr { .. }) => Some(false),
                _ => None,
            }))
        })
    }

    /// Puts each division that may trap behind the last call in front of the first effectful op
    /// that waits for it, or of the terminator. The program may not come back from that call.
    fn trap_after_calls(&mut self, block: &Block) {
        let divisions = traps::trapping_divisions(block.insts);
        if divisions.is_empty() {
            return;
        }
        let first_waiting = self.first_waiting();
        // The last call in front of each effectful op, and of the terminator.
        let mut last_call = vec![None];
        for (k, op) in block.effectful.iter().enumerate() {
            last_call.push(if traps::may_not_return(op) {
                Some(k)
            } else {
                last_call[k]
            });
        }
        for division in divisions {
            let u = self.of[&division];
            let first = first_waiting[u].unwrap_or(block.effectful.len());
            // An effectful op's unit has the op's own position.
            if let Some(call) = last_call[first] {
                self.before(call, u);
            }
        }
    }

    /// The first effectful op that comes after each unit, through any number of others.
    fn first_waiting(&self) -> Vec<Option<usize>> {
        let mut first: Vec<Option<usize>> = vec![None; self.all.len()];
        let mut waiting: Vec<usize> = self.all.iter().map(|u| u.succs.len()).collect();
        let mut ready: Vec<usize> = (0..waiting.len()).filter(|&u| waiting[u] == 0).collect();
        while let Some(u) = ready.pop() {
            let through = self.all[u].effect.or(first[u]);
            for &p in &self.all[u].preds {
                first[p] = first[p].into_iter().chain(through).min();
                waiting[p] -= 1;
                if waiting[p] == 0 {
                    ready.push(p);
                }
            }
        }
        first
    }

    fn add(&mut self, block: &Block, i: usize, inst: &ScheduledInst) {
        let owner = match (&inst.op, &inst.operands[..]) {
            _ if block.result_of.contains_key(&inst.dst) => Some(block.result_of[&inst.dst]),
            (Op::Pure(PureOp::Proj0 | PureOp::Proj1), [pair]) => self.of.get(pair).copied(),
            _ => None,
        };
        let u = owner.unwrap_or_else(|| {
            self.all.push(Unit {
                reads: inst.operands.iter().copied().collect(),
                writes_flags: writes_flags(&inst.op),
                ..Unit::default()
            });
            self.all.len() - 1
        });
        self.all[u].insts.push(i);
        self.all[u].defs.insert(inst.dst);
        self.of.insert(inst.dst, u);
    }

    /// Counts the components of a load's or store's address among what the access reads, which
    /// it does when lowering folds the address into it.
    fn read_folded_addresses(&mut self, block: &Block) {
        for unit in &mut self.all {
            let op = unit.effect.map(|k| &block.effectful[k]);
            let Some(EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. }) = op else {
                continue;
            };
            let made_by = |v| block.insts.iter().find(|i| i.dst == v);
            let Some(address) = addr.vreg().and_then(made_by) else {
                continue;
            };
            if matches!(address.op, Op::Pure(PureOp::Addr { .. })) {
                let components = address.operands.iter().filter(|v| v.0 != u32::MAX);
                unit.reads.extend(components);
            }
        }
    }

    /// The last effectful op each unit comes after, through any number of others.
    fn last_access(&self) -> Vec<Option<usize>> {
        let mut last = vec![None; self.all.len()];
        let mut waiting: Vec<usize> = self.all.iter().map(|u| u.preds.len()).collect();
        let mut ready: Vec<usize> = (0..waiting.len()).filter(|&u| waiting[u] == 0).collect();
        while let Some(u) = ready.pop() {
            let through = self.all[u].effect.max(last[u]);
            for &s in &self.all[u].succs {
                last[s] = through.max(last[s]);
                waiting[s] -= 1;
                if waiting[s] == 0 {
                    ready.push(s);
                }
            }
        }
        last
    }

    fn before(&mut self, first: usize, then: usize) {
        self.all[first].succs.insert(then);
        self.all[then].preds.insert(first);
    }

    /// Puts every reader of a parameter before the instruction that computes the value an
    /// edge out of the block writes over it.
    ///
    /// The other way round both are live at once, cannot share a register, and the edge
    /// copies one to the other: on a loop's back edge, a copy per iteration. A reader that
    /// itself depends on the new value is left alone.
    fn read_before_overwritten(&mut self, block: &Block) {
        if block.overwritten.is_empty() {
            return;
        }
        let insts = block
            .insts
            .iter()
            .map(|i| (&i.op, i.dst, i.operands.clone()));
        let late = LateReads::of(insts, block.effectful);
        for &(param, next) in block.overwritten {
            let Some(&def) = self.of.get(&next) else {
                continue;
            };
            let computes = |&i: &usize| {
                matches!(
                    block.insts[i].op,
                    Op::Mach(_) | Op::Pure(PureOp::Addr { .. })
                )
            };
            if self.all[def].effect.is_some() || !self.all[def].insts.iter().any(computes) {
                continue;
            }
            let mut after = BTreeSet::from([def]);
            let mut work = vec![def];
            while let Some(u) = work.pop() {
                work.extend(self.all[u].succs.iter().filter(|&&s| after.insert(s)));
            }
            let readers = late.insts(param).iter();
            let readers = readers.filter_map(|r| self.of.get(r).copied());
            let readers: BTreeSet<usize> = readers.chain(late.last_barrier(param)).collect();
            for reader in readers.difference(&after) {
                trace::fired("order-update");
                self.before(*reader, def);
            }
        }
    }
}

/// The state of the walk from the block's end.
struct Placement<'a> {
    policy: Policy,
    units: &'a Units,
    effectful: &'a [EffectfulOp],
    /// The values that take a register for as long as they are live: not the flags, and
    /// not what is as cheap to compute again.
    in_register: BTreeSet<VReg>,
    flags: &'a BTreeSet<VReg>,
    /// Read by something already placed, or after the block.
    live: BTreeSet<VReg>,
    placed: Vec<bool>,
    /// How many of a unit's successors are not placed yet.
    waiting: Vec<usize>,
    ready: BTreeSet<usize>,
    /// The unit whose flags the last reader placed takes. Nothing that writes flags may
    /// be placed before it is.
    wanted: Option<usize>,
    /// The last effectful op each unit comes after. Among equals the unit after the latest
    /// goes first: the accesses are placed in order, so the next one waits for it, and
    /// what an earlier one needs would be held until then.
    last_access: Vec<Option<usize>>,
}

impl<'a> Placement<'a> {
    fn new(block: &Block<'a>, units: &'a Units, policy: Policy) -> Self {
        // A projection's read of its pair is within a unit, and in no unit's `reads`.
        let by_units = units.all.iter().flat_map(|u| &u.reads);
        let by_insts = block.insts.iter().flat_map(|i| &i.operands);
        let read_here: BTreeSet<VReg> = by_units.chain(by_insts).copied().collect();
        let kept = block.insts.iter().filter(|i| !i.op.is_rematerializable());
        let waiting: Vec<usize> = units.all.iter().map(|u| u.succs.len()).collect();
        // What nothing here reads, the terminator or a later block does.
        let after = block.insts.iter().map(|i| i.dst);
        let after = after.filter(|v| !read_here.contains(v));
        Self {
            policy,
            units,
            effectful: block.effectful,
            in_register: kept
                .filter(|i| !is_marker(&i.op))
                .map(|i| i.dst)
                .chain(block.overwritten.iter().map(|&(param, _)| param))
                .filter(|v| !block.flags.contains(v))
                .collect(),
            flags: block.flags,
            live: after
                .chain(block.overwritten.iter().map(|&(_, next)| next))
                .collect(),
            placed: vec![false; units.all.len()],
            ready: (0..waiting.len()).filter(|&u| waiting[u] == 0).collect(),
            waiting,
            last_access: units.last_access(),
            wanted: block.branch_cond.and_then(|c| units.of.get(&c).copied()),
        }
    }

    /// The units, the block's last one first.
    fn run(mut self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.units.all.len());
        while let Some(u) = self.next() {
            self.place(u);
            order.push(u);
        }
        order
    }

    fn next(&self) -> Option<usize> {
        let key = |&u: &usize| {
            let access = self.last_access[u].filter(|_| self.policy == Policy::Held);
            let position = self.position(u);
            let last = (Reverse(access), Reverse(position));
            (self.loses_flags(u), self.turn(u), last)
        };
        self.ready.iter().copied().min_by_key(key)
    }

    /// Where the unit stood in the order the block came in, which settles what nothing
    /// else does. `BLITZ_ORDER` moves it by a few places.
    fn position(&self, u: usize) -> usize {
        let first = |u: usize| self.units.all[u].insts.first().copied();
        let at = first(u).or_else(|| {
            // A store comes behind what it stores.
            let preds = self.units.all[u].preds.iter();
            let as_given = self.policy == Policy::AsGiven;
            preds.filter_map(|&p| first(p)).max().filter(|_| as_given)
        });
        let at = at.unwrap_or(usize::MAX);
        trace::order_seed().map_or(at, |seed| {
            at.saturating_add((mix(seed, u as u64) % 8) as usize)
        })
    }

    fn place(&mut self, u: usize) {
        let unit = &self.units.all[u];
        self.ready.remove(&u);
        self.placed[u] = true;
        if self.wanted == Some(u) {
            self.wanted = None;
        }
        self.wanted = self.flags_source(u).or(self.wanted);
        for def in &unit.defs {
            self.live.remove(def);
        }
        self.live.extend(&unit.reads);
        for &p in &unit.preds {
            self.waiting[p] -= 1;
            if self.waiting[p] == 0 {
                self.ready.insert(p);
            }
        }
    }

    /// The unit that writes the flags `u` reads.
    fn flags_source(&self, u: usize) -> Option<usize> {
        let reads = self.units.all[u].reads.intersection(self.flags);
        reads.filter_map(|r| self.units.of.get(r).copied()).next()
    }

    /// Whether placing `u` now puts a write of the flags between a compare and a reader.
    /// The compare is then made twice (`flags_remat`).
    fn loses_flags(&self, u: usize) -> bool {
        let source = self.flags_source(u);
        let breaks_wanted = self.wanted.is_some_and(|wanted| {
            let other = source.is_some_and(|s| s != wanted);
            wanted != u && (self.units.all[u].writes_flags || other)
        });
        breaks_wanted || source.is_some_and(|s| self.overwritten_between(s, u))
    }

    /// Whether something that writes flags has to come after `source` and before `u`.
    fn overwritten_between(&self, source: usize, u: usize) -> bool {
        let mut seen = BTreeSet::from([u]);
        let mut work = vec![source];
        while let Some(w) = work.pop() {
            for &s in &self.units.all[w].succs {
                if !self.placed[s] && seen.insert(s) {
                    if self.units.all[s].writes_flags {
                        return true;
                    }
                    work.push(s);
                }
            }
        }
        false
    }

    fn turn(&self, u: usize) -> Turn {
        if self.wanted == Some(u) {
            return Turn::WantedFlags;
        }
        if self.policy == Policy::AsGiven {
            return Turn::Holds;
        }
        let unit = &self.units.all[u];
        match unit.effect.map(|k| &self.effectful[k]) {
            Some(EffectfulOp::Load { .. }) => Turn::Load,
            Some(_) => Turn::StoreOrCall,
            None => {
                let freed = unit.defs.intersection(&self.live);
                let freed = freed.filter(|d| !self.flags.contains(d)).count();
                if self.held_above(u, freed) {
                    Turn::Holds
                } else {
                    Turn::Frees
                }
            }
        }
    }

    /// The registers `reads` takes that are not in use already.
    fn newly_held(&self, reads: &BTreeSet<VReg>) -> BTreeSet<VReg> {
        let held = reads.intersection(&self.in_register);
        held.filter(|r| !self.live.contains(r)).copied().collect()
    }

    /// Whether more than `limit` registers are newly held above the expression `u` heads.
    ///
    /// The expression takes in what only it reads, as long as that holds no more: a sum
    /// of two products of values in use anyway holds nothing once it is all placed.
    fn held_above(&self, u: usize, limit: usize) -> bool {
        let mut held = self.newly_held(&self.units.all[u].reads);
        let mut expression = BTreeSet::from([u]);
        while held.len() > limit {
            let taken_in = held.iter().find_map(|r| {
                let &p = self.units.of.get(r)?;
                let unit = &self.units.all[p];
                let read_only_here = |s: &usize| expression.contains(s) || self.placed[*s];
                if unit.effect.is_some() || !unit.succs.iter().all(read_only_here) {
                    return None;
                }
                let mut next: BTreeSet<VReg> = held.difference(&unit.defs).copied().collect();
                next.extend(self.newly_held(&unit.reads));
                (next.len() <= held.len()).then_some((p, next))
            });
            let Some((p, next)) = taken_in else {
                return true;
            };
            expression.insert(p);
            held = next;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::condcode::CondCode;
    use crate::ir::effectful::EffOperand;
    use crate::ir::op::ClassId;
    use crate::ir::types::Type;
    use crate::test_utils::{add_inst, iconst_inst, inst, load};

    /// The results in the order they are computed in.
    fn ordered(block: &Block) -> Vec<u32> {
        let (order, groups) = order(block);
        let of = |i: &ScheduledInst| groups[&i.dst];
        assert!(order.is_sorted_by_key(of), "groups go up along the block");
        order.iter().map(|i| i.dst.0).collect()
    }

    static NO_FLAGS: BTreeSet<VReg> = BTreeSet::new();
    static NO_RESULTS: BTreeMap<VReg, usize> = BTreeMap::new();

    fn pure(insts: &[ScheduledInst]) -> Block<'_> {
        Block {
            insts,
            effectful: &[],
            result_of: &NO_RESULTS,
            overwritten: &[],
            branch_cond: None,
            flags: &NO_FLAGS,
        }
    }

    fn load_from(addr: u32, result: u32) -> EffectfulOp {
        let committed = |v: u32| EffOperand::Committed {
            class: ClassId(v),
            vreg: VReg(v),
        };
        let mut op = load(ClassId(addr), Type::I64, ClassId(result));
        if let EffectfulOp::Load {
            addr: a, result: r, ..
        } = &mut op
        {
            (*a, *r) = (committed(addr), committed(result));
        }
        op
    }

    /// The same forty multiplications and 160 other instructions in two orders.
    #[test]
    fn multiplications_that_pile_up_are_spread_out() {
        let spread = [true, false, false, false, false].repeat(40);
        let packed = [vec![true; 40], vec![false; 160]].concat();
        assert_eq!(through(spread.into_iter()), (200 + 1, false));
        // Six wait and the seventh keeps all behind it out: the last goes in when the
        // multiplier gets to the one six in front of it.
        let (time, piled_up) = through(packed.into_iter());
        assert!(piled_up && time > 300, "{time}");
    }

    /// Two running sums over two pairs of loads, as an unrolled loop has them: both take
    /// in the second pair before either goes on to the first, whose results would
    /// otherwise wait in registers for the second pair's loads.
    #[test]
    fn what_the_last_access_waits_for_goes_first() {
        let param = |k| inst(Op::Pure(PureOp::BlockParam(1, k, Type::I64)), k, &[]);
        let loaded = |k| inst(Op::Pseudo(PseudoOp::LoadResult(k, Type::I64)), 10 + k, &[]);
        let insts = [
            param(0),
            param(1),
            inst(Op::Pure(PureOp::Param(0, Type::I64)), 2, &[]),
            loaded(0),
            loaded(1),
            loaded(2),
            loaded(3),
            add_inst(22, 12, 13),
            inst(Op::Mach(MachOp::X86Sub), 23, &[12, 13]),
            add_inst(20, 10, 11),
            inst(Op::Mach(MachOp::X86Sub), 21, &[10, 11]),
            add_inst(30, 0, 20),
            add_inst(31, 1, 21),
            add_inst(32, 30, 22),
            add_inst(33, 31, 23),
        ];
        let block = Block {
            effectful: &[10, 11, 12, 13].map(|result| load_from(2, result)),
            result_of: &BTreeMap::from([10, 11, 12, 13].map(|v| (VReg(v), v as usize - 10))),
            overwritten: &[(VReg(0), VReg(32)), (VReg(1), VReg(33))],
            ..pure(&insts)
        };
        let order = ordered(&block);
        let at = |v| order.iter().position(|&o| o == v);
        assert!(at(30) < at(12) && at(31) < at(12), "{order:?}");
    }

    /// A compare alone, not half of a pair, is kept next to its reader too.
    #[test]
    fn a_compare_stays_next_to_the_cmov_that_reads_it() {
        let compare = MachOp::X86CmpI {
            imm: 0,
            ty: Type::I64,
        };
        let insts = [
            iconst_inst(0, 1),
            inst(Op::Mach(compare), 1, &[0]),
            add_inst(2, 0, 0),
            inst(Op::Mach(MachOp::X86Cmov(CondCode::Ne)), 3, &[1, 2, 0]),
        ];
        let block = Block {
            flags: &BTreeSet::from([VReg(1)]),
            ..pure(&insts)
        };
        assert_eq!(ordered(&block), [0, 2, 1, 3]);
    }

    /// Nothing that writes flags comes between the compare and the branch.
    #[test]
    fn the_branch_keeps_its_flags() {
        let insts = [
            iconst_inst(0, 1),
            inst(Op::Mach(MachOp::X86Sub), 1, &[0, 0]),
            inst(Op::Pure(PureOp::Proj1), 2, &[1]),
            add_inst(3, 0, 0),
        ];
        let block = Block {
            branch_cond: Some(VReg(2)),
            flags: &BTreeSet::from([VReg(2)]),
            ..pure(&insts)
        };
        assert_eq!(ordered(&block), [0, 3, 1, 2]);
    }

    /// The counter steps after its last reader, and the edge has nothing to copy.
    #[test]
    fn a_parameter_is_read_before_it_is_overwritten() {
        let insts = [
            inst(Op::Pure(PureOp::BlockParam(1, 0, Type::I64)), 0, &[]),
            iconst_inst(1, 1),
            add_inst(2, 0, 1),
            add_inst(3, 0, 0),
        ];
        let block = Block {
            overwritten: &[(VReg(0), VReg(2))],
            ..pure(&insts)
        };
        assert_eq!(ordered(&block).last(), Some(&2));
    }

    /// RAX and RDX hold a division's results until its projections move them.
    #[test]
    fn nothing_comes_between_a_division_and_its_projections() {
        let insts = [
            iconst_inst(0, 7),
            inst(Op::Mach(MachOp::X86Idiv(Type::I64)), 1, &[0, 0]),
            inst(Op::Pure(PureOp::Proj0), 2, &[1]),
            inst(Op::Pure(PureOp::Proj1), 3, &[1]),
            add_inst(4, 2, 0),
            add_inst(5, 4, 3),
        ];
        let order = ordered(&pure(&insts));
        let at = order.iter().position(|&v| v == 1).unwrap();
        assert_eq!(
            BTreeSet::from([order[at + 1], order[at + 2]]),
            BTreeSet::from([2, 3])
        );
    }
}
