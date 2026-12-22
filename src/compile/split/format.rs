//! What `BLITZ_DEBUG=split` prints.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::egraph::extract::VReg;
use crate::regalloc::{SlotAllocator, SlotOwner, VRegBitSet};
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::reg::RegClass;

use super::plan::{OperandRewrite, SplitPlan};

/// Formats a block's per-instruction pressure next to the live sets that produced
/// it, so a disagreement with the allocator's chromatic number can be read off
/// directly instead of re-derived.
pub(super) fn pressure(
    schedule: &[ScheduledInst],
    gpr_pressure: &[u32],
    xmm_pressure: &[u32],
    live_sets: &[VRegBitSet],
    vreg_classes: &BTreeMap<VReg, RegClass>,
) -> String {
    let mut out = String::new();
    for i in 0..=schedule.len() {
        let (gpr, xmm) = (
            gpr_pressure.get(i).copied().unwrap_or(0),
            xmm_pressure.get(i).copied().unwrap_or(0),
        );
        let live = live_sets.get(i).map(|s| {
            let mut v: Vec<String> = s
                .iter()
                .map(|r| match vreg_classes.get(&r) {
                    Some(RegClass::XMM) => format!("v{}x", r.0),
                    _ => format!("v{}", r.0),
                })
                .collect();
            v.sort();
            v.join(",")
        });
        match schedule.get(i) {
            Some(inst) => {
                let ops: Vec<u32> = inst.operands.iter().map(|v| v.0).collect();
                writeln!(
                    out,
                    "  [{i:>3}] gpr={gpr:>2} xmm={xmm:>2} | v{} = {:?}({ops:?}) live_before={{{}}}",
                    inst.dst.0,
                    inst.op,
                    live.unwrap_or_default(),
                )
            }
            None => writeln!(
                out,
                "  [exit] gpr={gpr:>2} xmm={xmm:>2} | live_out={{{}}}",
                live.unwrap_or_default(),
            ),
        }
        .unwrap();
    }
    out
}

/// Formats the split plan: what got inserted where, and how operands moved.
pub(super) fn plan(plan: &SplitPlan, slots: &SlotAllocator) -> String {
    let mut out = String::new();
    for (block, insertions) in plan.insertions.iter().enumerate() {
        for (at, inst) in insertions {
            let ops: Vec<u32> = inst.operands.iter().map(|v| v.0).collect();
            writeln!(
                out,
                "  insert b{block} before [{at}]: v{} = {:?}({ops:?})",
                inst.dst.0, inst.op
            )
            .unwrap();
        }
    }
    for OperandRewrite {
        block,
        inst,
        operand,
        to,
    } in &plan.rewrites
    {
        writeln!(out, "  rewrite b{block}[{inst}].op{operand} -> {to:?}").unwrap();
    }
    for (class, vreg) in &plan.reload_classes {
        writeln!(out, "  segment c{} -> {vreg:?}", class.0).unwrap();
    }
    for vreg in &plan.shortened {
        writeln!(out, "  end {vreg:?} at its last reference").unwrap();
    }
    for ((block, index), info) in &plan.slot_params {
        writeln!(
            out,
            "  slot-spilled param b{block}#{index}: {:?} slot={} {:?}",
            info.vreg, info.slot, info.reg_class
        )
        .unwrap();
    }
    let mine = slots.cells_owned_by(SlotOwner::Splitter);
    writeln!(
        out,
        "  function slots={} ({mine} owned by the splitter)",
        slots.count(),
    )
    .unwrap();
    out
}
