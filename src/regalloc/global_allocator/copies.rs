//! The copies lowering emits for two-address instructions, and which copies are
//! behind a merge.

use std::collections::BTreeSet;

use crate::egraph::extract::VReg;
use crate::ir::op::{MachOp, Op, PureOp};
use crate::regalloc::coalesce::CoalesceAliases;
use crate::regalloc::coloring::ColorHints;
use crate::regalloc::interference::division_results;
use crate::regalloc::interference::result_shares_operand;
use crate::schedule::scheduler::ScheduledInst;

/// The operands whose register `inst`'s result could take over, paired with the
/// result. `first` is the one the instruction overwrites, and an op that can swap
/// its operands offers the other too.
fn reuse_pairs(inst: &ScheduledInst, first: usize) -> impl Iterator<Item = (VReg, VReg)> + '_ {
    std::iter::once(first)
        .chain(inst.op.swapped_two_address_src())
        .filter_map(|k| inst.operands.get(k))
        .filter(|&&src| src != inst.dst)
        .map(|&src| (src, inst.dst))
}

/// The two-address results paired with the operand each wants to share a register
/// with, as `(operand, result)` copies for coalescing.
///
/// Lowering emits `mov dst, operand` where the two differ, after allocation, when
/// nothing can remove it. A colour hint works only if the operand is coloured
/// first. Merged, the two are one VReg and there is no copy. An operand still live
/// after the instruction interferes with the result, and coalescing declines it.
///
/// A result nothing reads as a value is left alone. Lowering emits `sub` with a
/// dead difference as `cmp`, and can tell only while the result has its own VReg.
pub(super) fn two_address_pairs(schedules: &[Vec<ScheduledInst>]) -> Vec<(VReg, VReg)> {
    let read: BTreeSet<VReg> = schedules
        .iter()
        .flatten()
        .filter(|inst| !matches!(inst.op, Op::Pure(PureOp::Proj1)))
        .flat_map(|inst| inst.operands.iter().copied())
        .collect();
    let mut pairs = Vec::new();
    for sched in schedules {
        let div_dsts = division_results(sched);
        for inst in sched.iter().filter(|inst| read.contains(&inst.dst)) {
            if let Some(first) = result_shares_operand(inst, &div_dsts) {
                pairs.extend(reuse_pairs(inst, first));
            }
        }
    }
    pairs
}

/// Which VRegs want to share a colour, for the pairs that did not merge.
///
/// Each end hints at the other, since the colourer takes a hint only from a VReg
/// it has coloured and reaches the two in no particular order.
///
/// A zero extension and its operand are such a pair. The extension goes where the bits are
/// clear already and the two share a register (`emit::dead_inst`). They are never merged:
/// an instruction's width is its result's type, and the two types differ. A parameter's upper
/// bits are undefined (System V AMD64 ABI 3.2.3), so its extension always stays.
pub(super) fn two_address_hints(schedules: &[Vec<ScheduledInst>]) -> ColorHints {
    let mut hints = ColorHints::new();
    let insts = || schedules.iter().flatten();
    let is_param = |inst: &&ScheduledInst| matches!(inst.op, Op::Pure(PureOp::Param(..)));
    let params: BTreeSet<VReg> = insts().filter(is_param).map(|inst| inst.dst).collect();
    for inst in insts() {
        let extends = matches!(inst.op, Op::Mach(MachOp::X86Movzx { .. }))
            && !params.contains(&inst.operands[0]);
        let Some(first) = inst.op.two_address_src().or(extends.then_some(0)) else {
            continue;
        };
        for (src, dst) in reuse_pairs(inst, first) {
            let (src, dst) = (src.0 as usize, dst.0 as usize);
            hints.entry(dst).or_default().push(src);
            hints.entry(src).or_default().push(dst);
        }
    }
    hints
}

/// The copies with an end in one of `groups`, which are what built those groups.
/// Denying them all splits the groups back apart.
pub(super) fn merges_behind(
    groups: &[VReg],
    copy_pairs: &[(usize, usize)],
    aliases: &CoalesceAliases,
) -> Vec<(usize, usize)> {
    let in_groups = |v: usize| groups.contains(&aliases.resolve(VReg(v as u32)));
    copy_pairs
        .iter()
        .copied()
        .filter(|&(src, dst)| in_groups(src) || in_groups(dst))
        .collect()
}
