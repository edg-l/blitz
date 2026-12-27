//! The stores that fill the slots of block parameters living in the frame.
//!
//! [`super::split`] decides which parameters live in a slot. Every edge into such a
//! parameter's block has to leave its argument there.

use std::cmp::Reverse;
use std::collections::BTreeSet;

use crate::egraph::extract::VReg;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::regalloc::VRegBitSet;
use crate::regalloc::coloring::colors_at_once;
use crate::regalloc::global_liveness::compute_global_liveness;
use crate::regalloc::slot_bytes;
use crate::regalloc::slots::SlotOwner;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::reg::RegClass;

use crate::trace;

use super::barrier::{
    remove_terminator_arg_operands, terminator_arg_classes, terminator_arg_destinations,
    terminator_arg_operands, terminator_edges, terminator_uses,
};
use super::cfg::{self, DomOrder};
use super::split::SlotSpilledParamInfo;
use super::state::FnState;

/// A terminator argument whose destination parameter lives in a slot.
#[derive(Clone)]
pub(super) struct SlotArg {
    pub arg_idx: u32,
    pub vreg: VReg,
    dest: (BlockId, u32),
    pub info: SlotSpilledParamInfo,
}

/// Turns the terminator arguments bound for a slot into stores of their own.
///
/// The terminator's operands are one parallel copy, which needs every argument
/// readable at one point, so sixteen slot-bound arguments left there still ask
/// for sixteen registers at once. A store clobbers no other argument's register,
/// so these go one at a time.
///
/// A store in the block runs whichever way its branch goes. Where the other way still
/// reads the slot, as code after a loop reads the last round's parameter, the argument
/// stays an operand and `edge_copies` stores it on its own edge. Where the registers do
/// not hold all of those at the branch, some are parked: stored to a slot of their own,
/// which `edge_copies` copies to the parameter's.
///
/// Decided per argument, by the destination it feeds. An edge can pass one
/// routed parameter's VReg to a different parameter. `edge_copies` reads an
/// argument index with no operand as one whose slot needs nothing more.
pub(super) fn store_slot_arguments(
    st: &mut FnState,
    dom: &DomOrder,
    cfg_succs: &[smallvec::SmallVec<[usize; 2]>],
) {
    drop_filled_arguments(st, dom);
    if st.slot_params.is_empty() {
        return;
    }
    let live = SlotLiveness::of(st);
    let mut stays = false;
    for block_idx in 0..st.func.blocks.len() {
        let (on_edge, in_block): (Vec<_>, Vec<_>) = slot_args(st, block_idx)
            .into_iter()
            .partition(|arg| live.needed_past_another_edge(block_idx, arg));
        if !on_edge.is_empty() {
            trace::fired("store-on-edge");
            stays = true;
        }
        let stores = in_block.into_iter().map(|arg| (arg.info.slot, arg));
        store_in_block(st, block_idx, stores.collect());
    }
    if stays {
        park_excess(st, cfg_succs);
    }
}

/// Parks arguments that stay for their edge, in the blocks where more values are live at
/// the terminator than there are registers.
fn park_excess(st: &mut FnState, cfg_succs: &[smallvec::SmallVec<[usize; 2]>]) {
    let uses = terminator_uses(&st.schedules);
    let live = compute_global_liveness(&st.schedules, cfg_succs, &uses);
    for block_idx in 0..st.func.blocks.len() {
        let args = slot_args(st, block_idx);
        if args.is_empty() {
            continue;
        }
        let mut at_end = live.live_out[block_idx].clone();
        at_end.union_with(&uses[block_idx]);
        let mut parked = Vec::new();
        for class in [RegClass::GPR, RegClass::XMM] {
            let is_of_class = |vreg: usize| {
                let ty = st.vreg_types.get(&VReg(vreg as u32));
                ty.map_or(RegClass::GPR, Type::reg_class) == class
            };
            let held = at_end.iter().filter(|&vreg| is_of_class(vreg)).count();
            let room = colors_at_once(class, st.frame_pointer) as usize;
            let of_class = args.iter().filter(|arg| arg.info.reg_class == class);
            parked.extend(of_class.take(held.saturating_sub(room)).cloned());
        }
        let mut stores = Vec::new();
        for arg in parked {
            let bytes = slot_bytes(arg.vreg, &st.vreg_types);
            let slot = st.slots.alloc_bytes(SlotOwner::Splitter, bytes) as i64;
            trace::fired("parked-argument");
            st.parked_args.insert((block_idx, arg.arg_idx), slot);
            stores.push((slot, arg));
        }
        store_in_block(st, block_idx, stores);
    }
}

/// Stores each argument to the slot beside it, and removes it from the terminator.
fn store_in_block(st: &mut FnState, block_idx: usize, args: Vec<(i64, SlotArg)>) {
    remove_arguments(st, block_idx, args.iter().map(|(_, arg)| arg));
    let mut stores: Vec<(usize, ScheduledInst)> = Vec::new();
    for (slot, arg) in &args {
        let store = ScheduledInst {
            op: Op::Pseudo(PseudoOp::spill_store(*slot, arg.info.reg_class)),
            dst: st.fresh_vreg(),
            operands: vec![arg.vreg],
            line: Line::NONE,
        };
        stores.push((
            last_needed(&st.schedules[block_idx], arg.vreg, *slot),
            store,
        ));
    }
    // Descending, so an insertion never moves a position not yet used.
    stores.sort_by_key(|&(at, _)| Reverse(at));
    for (at, store) in stores {
        st.schedules[block_idx].insert(at, store);
    }
}

/// Removes the arguments whose slot holds their value already, and the reloads that only they
/// read.
fn drop_filled_arguments(st: &mut FnState, dom: &DomOrder) {
    for block_idx in 0..st.func.blocks.len() {
        let mut args = slot_args(st, block_idx);
        let classes = terminator_arg_classes(terminator(st, block_idx));
        args.retain(|arg| {
            slot_already_filled(st, dom, block_idx, arg, &classes)
                || loaded_from(&st.schedules[block_idx], arg.vreg, arg.info.slot)
        });
        if args.is_empty() {
            continue;
        }
        remove_arguments(st, block_idx, args.iter());
        let schedule = &mut st.schedules[block_idx];
        let mut unread: BTreeSet<VReg> = args.iter().map(|arg| arg.vreg).collect();
        for operand in schedule.iter().flat_map(|inst| &inst.operands) {
            unread.remove(operand);
        }
        schedule.retain(|inst| !(is_reload(inst) && unread.contains(&inst.dst)));
    }
}

fn is_reload(inst: &ScheduledInst) -> bool {
    inst.op.spill_slot().is_some() && !inst.op.is_spill_store()
}

/// Whether the block reads `vreg` out of `slot` and leaves the slot as it is.
fn loaded_from(schedule: &[ScheduledInst], vreg: VReg, slot: i64) -> bool {
    let mut of_slot = schedule.iter().filter(|i| i.op.spill_slot() == Some(slot));
    of_slot
        .clone()
        .any(|inst| is_reload(inst) && inst.dst == vreg)
        && of_slot.all(is_reload)
}

fn terminator<'a>(st: &FnState<'a>, block_idx: usize) -> &'a EffectfulOp {
    let ops = &st.func.blocks[block_idx].ops;
    ops.last().expect("block must have terminator")
}

/// The arguments of a block's terminator that are bound for a slot and are still operands.
pub(super) fn slot_args(st: &FnState, block_idx: usize) -> Vec<SlotArg> {
    let dests = terminator_arg_destinations(terminator(st, block_idx));
    let operands = terminator_arg_operands(&st.schedules[block_idx]).into_iter();
    let bound = operands.filter_map(|(arg_idx, vreg)| {
        let &dest = dests.get(arg_idx as usize)?;
        let info = st.slot_params.get(&dest)?.clone();
        Some(SlotArg {
            arg_idx,
            vreg,
            dest,
            info,
        })
    });
    bound.collect()
}

pub(super) fn remove_arguments<'a>(
    st: &mut FnState,
    block_idx: usize,
    args: impl Iterator<Item = &'a SlotArg>,
) {
    let indices: BTreeSet<u32> = args.map(|arg| arg.arg_idx).collect();
    remove_terminator_arg_operands(&mut st.schedules[block_idx], &indices);
}

/// One way out of a block.
pub(super) struct Edge {
    pub target: usize,
    /// The slots its arguments are bound for, by argument number.
    pub writes: Vec<(u32, i64)>,
    /// The slots its arguments wait in.
    reads: Vec<i64>,
}

/// The ways out of a block.
fn edges(st: &FnState, block_idx: usize) -> Vec<Edge> {
    let (targets, first_of_false) = match terminator(st, block_idx) {
        EffectfulOp::Jump { target, args } => (vec![*target], args.len()),
        EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            ..
        } => (vec![*bb_true, *bb_false], true_args.len()),
        switch @ EffectfulOp::Switch { .. } => {
            let targets = terminator_edges(switch).into_iter();
            (targets.map(|(target, _)| target).collect(), 0)
        }
        _ => return vec![],
    };
    let dests = terminator_arg_destinations(terminator(st, block_idx));
    let parked = (0..).zip(&dests).filter_map(|(arg_idx, dest)| {
        st.parked_args.get(&(block_idx, arg_idx))?;
        Some((arg_idx, st.slot_params.get(dest)?.slot))
    });
    let operands = slot_args(st, block_idx).into_iter();
    let args: Vec<(u32, i64)> = operands
        .map(|arg| (arg.arg_idx, arg.info.slot))
        .chain(parked)
        .collect();
    let ways = targets.into_iter().enumerate();
    let edges = ways.map(|(way, target)| {
        let is_own = |arg_idx: u32| (arg_idx as usize >= first_of_false) == (way == 1);
        let writes: Vec<(u32, i64)> = args
            .iter()
            .copied()
            .filter(|&(arg_idx, _)| is_own(arg_idx))
            .collect();
        let parked = writes
            .iter()
            .filter_map(|&(arg_idx, _)| st.parked_args.get(&(block_idx, arg_idx)));
        Edge {
            target: cfg::block_index(st.func, target),
            reads: parked.copied().collect(),
            writes,
        }
    });
    edges.collect()
}

/// The key of a slot in a [`VRegBitSet`], which is a set of small numbers.
pub(super) fn slot_key(slot: i64) -> VReg {
    VReg(slot as u32)
}

/// The slots each block reads before anything writes them, for its own use or that of the
/// blocks after it.
pub(super) struct SlotLiveness {
    edges: Vec<Vec<Edge>>,
    live_in: Vec<VRegBitSet>,
}

impl SlotLiveness {
    pub(super) fn of(st: &FnState) -> Self {
        let count = st.func.blocks.len();
        let mut live = SlotLiveness {
            edges: (0..count).map(|block_idx| edges(st, block_idx)).collect(),
            live_in: Vec::new(),
        };
        let mut writes = Vec::with_capacity(count);
        for sched in &st.schedules {
            let (mut read, mut written) = (VRegBitSet::default(), VRegBitSet::default());
            for inst in sched {
                let Some(slot) = inst.op.spill_slot().map(slot_key) else {
                    continue;
                };
                if inst.op.is_spill_store() {
                    written.insert(slot);
                } else if !written.contains(slot) {
                    read.insert(slot);
                }
            }
            live.live_in.push(read);
            writes.push(written);
        }
        // What the way into each successor or the block itself writes, for each edge.
        let mut covered: Vec<Vec<VRegBitSet>> = Vec::with_capacity(count);
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); count];
        for (block_idx, written) in writes.into_iter().enumerate() {
            let of_edge = |edge: &Edge| {
                let mut covered = written.clone();
                covered.extend(edge.writes.iter().map(|&(_, slot)| slot_key(slot)));
                covered
            };
            covered.push(live.edges[block_idx].iter().map(of_edge).collect());
            for edge in &live.edges[block_idx] {
                preds[edge.target].push(block_idx);
                let read = edge.reads.iter().map(|&slot| slot_key(slot));
                live.live_in[block_idx].extend(read.filter(|&slot| !written.contains(slot)));
            }
        }
        let mut stale = vec![true; count];
        let mut changed = true;
        while changed {
            changed = false;
            for block_idx in (0..count).rev() {
                if !std::mem::take(&mut stale[block_idx]) {
                    continue;
                }
                let mut slots = std::mem::take(&mut live.live_in[block_idx]);
                let mut grown = false;
                for (edge, covered) in live.edges[block_idx].iter().zip(&covered[block_idx]) {
                    // A block that leads to itself gains nothing by that edge.
                    if edge.target != block_idx {
                        grown |= slots.union_without(&live.live_in[edge.target], covered);
                    }
                }
                live.live_in[block_idx] = slots;
                if grown {
                    changed = true;
                    for &pred in &preds[block_idx] {
                        stale[pred] = true;
                    }
                }
            }
        }
        live
    }

    pub(super) fn live_in(&self, block_idx: usize) -> &VRegBitSet {
        &self.live_in[block_idx]
    }

    pub(super) fn edges(&self, block_idx: usize) -> &[Edge] {
        &self.edges[block_idx]
    }

    /// The slots read past the end of a block with what they hold there.
    pub(super) fn live_out(&self, block_idx: usize) -> VRegBitSet {
        let mut slots = VRegBitSet::default();
        for edge in &self.edges[block_idx] {
            slots.union_with(&self.read_past(edge));
        }
        slots
    }

    /// The slots read on `edge` or past it with what they hold on the way into it.
    fn read_past(&self, edge: &Edge) -> VRegBitSet {
        let mut slots = self.live_in[edge.target].clone();
        for &(_, written) in &edge.writes {
            slots.remove(slot_key(written));
        }
        slots.extend(edge.reads.iter().map(|&slot| slot_key(slot)));
        slots
    }

    /// Whether a way out of the block other than the argument's own reads the argument's
    /// slot as it is, or writes it.
    fn needed_past_another_edge(&self, block_idx: usize, arg: &SlotArg) -> bool {
        let slot = arg.info.slot;
        let is_own = |edge: &Edge| edge.writes.iter().any(|&(idx, _)| idx == arg.arg_idx);
        let writes = |edge: &Edge| edge.writes.iter().any(|&(_, written)| written == slot);
        let reads = |edge: &Edge| {
            edge.reads.contains(&slot) || self.live_in[edge.target].contains(slot_key(slot))
        };
        let mut others = self.edges[block_idx].iter().filter(|edge| !is_own(edge));
        others.any(|edge| writes(edge) || reads(edge))
    }
}

/// Whether the slot holds the argument's value without a store: the edge is a
/// back edge and the argument is the parameter itself, which the forward edge
/// into the loop stored.
///
/// Both halves are needed. On a forward edge an argument equal to its parameter
/// is the value arriving for the first time. The class says whether it is the
/// parameter, since two values can share a VReg.
fn slot_already_filled(
    st: &FnState,
    dom: &DomOrder,
    block_idx: usize,
    arg: &SlotArg,
    arg_classes: &[ClassId],
) -> bool {
    let (dest_block, param_idx) = arg.dest;
    let dest_idx = cfg::block_index(st.func, dest_block);
    if !dom.dominates(dest_idx, block_idx) {
        return false;
    }
    let same_class = arg_classes
        .get(arg.arg_idx as usize)
        .zip(st.block_param_map.get(&arg.dest))
        .is_some_and(|(&arg_class, &param_class)| {
            let uf = &st.egraph.unionfind;
            uf.find_immutable(arg_class) == uf.find_immutable(param_class)
        });
    same_class
        || arg.vreg == arg.info.vreg
        || st.func.blocks[dest_idx].param_vreg(param_idx) == Some(arg.vreg)
}

/// The first position in `sched` where `vreg` can be stored into `slot`.
///
/// Right after the value's definition or last other use, so that its register is
/// free from there on. Not before a reload of the same slot, which reads this
/// iteration's parameter while the store carries the next one's. And not between
/// a division and the projections that take its results out of RAX and RDX.
fn last_needed(sched: &[ScheduledInst], vreg: VReg, slot: i64) -> usize {
    let holds_back = |inst: &ScheduledInst| match inst.op {
        Op::Pseudo(PseudoOp::TerminatorArgs(_)) => false,
        Op::Pseudo(PseudoOp::SpillLoad(s) | PseudoOp::XmmSpillLoad(s)) if s == slot => true,
        _ => inst.dst == vreg || inst.operands.contains(&vreg),
    };
    let mut at = sched.iter().rposition(holds_back).map_or(0, |i| i + 1);
    while sched
        .get(at)
        .is_some_and(|inst| matches!(inst.op, Op::Pure(PureOp::Proj0 | PureOp::Proj1)))
    {
        at += 1;
    }
    at
}
