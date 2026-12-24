//! Which loops wait on a chain of results rather than on the machine's width.
//!
//! A shift-and-add form of a multiply saves a cycle and costs two more instructions. Where a
//! loop's rounds are chained through the product the cycle is worth having. Where the loop
//! has more arithmetic than the units can start, the instructions cost more than it saves.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::emit::const_mul::has_short_form;
use crate::ir::effectful::{EffectfulOp, SyncOp, TermArgs};
use crate::ir::op::{BitEnd, MachOp, Op, PseudoOp, PureOp};

use super::cfg;
use super::state::FnState;

/// Integer operations the machine starts each cycle: the ALU count of Zen 3 and Skylake.
const ALUS: u32 = 4;

/// Rounds simulated before the time per round is read off, and the rounds it is read over.
/// A chain through several parameters takes as many rounds as it has parameters to settle.
const SETTLE: u32 = 8;
const MEASURE: u32 = 8;

/// The blocks of every innermost loop whose rounds stay chained through a result for longer
/// than its arithmetic takes, counting each multiply that has a short form as that form.
///
/// Read before the splitter runs. After it a chain can go through a frame slot, which no
/// operand shows.
pub(super) fn latency_bound_blocks(st: &FnState) -> BTreeSet<usize> {
    let short = |block: usize| {
        let ops = st.schedules[block].iter().map(|inst| &inst.op);
        ops.filter(|op| matches!(op, Op::Mach(MachOp::X86ImulI(k)) if has_short_form(*k)))
            .count() as u32
    };
    let mut bound = BTreeSet::new();
    if (0..st.schedules.len()).all(|block| short(block) == 0) {
        return bound;
    }
    let loops = cfg::natural_loops(st.func);
    let order = cfg::compute_rpo(st.func);
    for (&header, body) in &loops {
        let innermost = !body.iter().any(|b| *b != header && loops.contains_key(b));
        let extra: u32 = body.iter().map(|&b| short(b)).sum();
        if !innermost || extra == 0 {
            continue;
        }
        let blocks: Vec<usize> = order.iter().copied().filter(|b| body.contains(b)).collect();
        let work: u32 = blocks
            .iter()
            .flat_map(|&b| &st.schedules[b])
            .filter(|inst| latency(&inst.op) > 0)
            .count() as u32;
        if chained_cycles(st, &blocks) * ALUS >= (work + extra) * MEASURE {
            bound.extend(body);
        }
    }
    bound
}

/// The cycles [`MEASURE`] rounds of a loop take when nothing but its results holds it up.
///
/// `blocks` are the loop's, header first and in reverse postorder. Every block counts as
/// run, so of two arms the slower one decides.
fn chained_cycles(st: &FnState, blocks: &[usize]) -> u32 {
    let index: BTreeMap<_, _> = blocks.iter().map(|&b| (st.func.blocks[b].id, b)).collect();
    let mut ready: BTreeMap<VReg, u32> = BTreeMap::new();
    let mut settled = 0;
    let mut last = 0;
    for round in 0..SETTLE + MEASURE {
        // What the back edges pass is the header's from the next round on.
        let mut passed: BTreeMap<VReg, u32> = BTreeMap::new();
        for &block in blocks {
            for inst in &st.schedules[block] {
                if matches!(inst.op, Op::Pure(PureOp::BlockParam(..))) {
                    continue;
                }
                let operands = inst.operands.iter().filter_map(|v| ready.get(v));
                let start = operands.copied().max().unwrap_or(0);
                ready.insert(inst.dst, start + latency(&inst.op));
            }
            for_each_edge(st, block, |target, param, arg| {
                let Some(&to) = index.get(&target) else {
                    return;
                };
                let Some(param) = st.func.blocks[to].param_vreg(param) else {
                    return;
                };
                let at = ready.get(&arg).copied().unwrap_or(0);
                let slot = passed.entry(param).or_insert(0);
                *slot = (*slot).max(at);
                if to != blocks[0] {
                    ready.insert(param, *slot);
                }
            });
        }
        last = passed.values().copied().max().unwrap_or(0);
        if round + 1 == SETTLE {
            settled = last;
        }
        ready.extend(passed);
    }
    last - settled
}

/// Calls `f` with the target, parameter index and argument of everything `block` passes.
fn for_each_edge(st: &FnState, block: usize, mut f: impl FnMut(u32, u32, VReg)) {
    let mut each = |target, args: &TermArgs| {
        for (i, arg) in args.as_committed().into_iter().flatten().enumerate() {
            f(target, i as u32, arg.vreg);
        }
    };
    match st.func.blocks[block].ops.last() {
        Some(EffectfulOp::Jump { target, args }) => each(*target, args),
        Some(EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        }) => {
            each(*bb_true, true_args);
            each(*bb_false, false_args);
        }
        _ => {}
    }
}

/// Cycles from an operation's last operand to its result, and 0 for what emits nothing.
fn latency(op: &Op) -> u32 {
    match op {
        Op::Mach(MachOp::X86Trunc { .. }) => 0,
        Op::Mach(MachOp::X86ImulI(_) | MachOp::X86Imul3) => 3,
        Op::Mach(MachOp::X86BitScan(BitEnd::Low)) => 2,
        Op::Mach(MachOp::X86BitScan(BitEnd::High)) => 4,
        Op::Mach(MachOp::X86Lookup(_) | MachOp::X86MulWide { .. }) => 4,
        Op::Mach(MachOp::X86Idiv(_) | MachOp::X86Div(_)) => 20,
        Op::Mach(
            MachOp::X86Addsd
            | MachOp::X86Subsd
            | MachOp::X86Mulsd
            | MachOp::X86Addss
            | MachOp::X86Subss
            | MachOp::X86Mulss,
        ) => 4,
        Op::Mach(_) => 1,
        Op::Pseudo(PseudoOp::LoadResult(..)) => 4,
        Op::Pseudo(PseudoOp::SyncResult(_, SyncOp::Load, _)) => 4,
        // A locked instruction, on a line this core already owns.
        Op::Pseudo(PseudoOp::SyncResult(..)) => 18,
        Op::Pseudo(PseudoOp::StoreBarrier) => 1,
        _ => 0,
    }
}
