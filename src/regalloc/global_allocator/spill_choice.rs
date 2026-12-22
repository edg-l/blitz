//! Which values a round of the spill loop takes out of the register file.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::trace;
use crate::x86::reg::RegClass;

use super::Attempt;
use super::colour::Colouring;
use super::graph::Interference;

impl Colouring {
    /// The class to relieve first.
    pub(super) fn overfull_class(&self) -> RegClass {
        if self.gpr_overshoot > 0 {
            RegClass::GPR
        } else {
            RegClass::XMM
        }
    }
}

impl Attempt<'_> {
    /// Chooses the values to spill after a colouring that did not fit, by index.
    ///
    /// A spill removes a value from the points it is live *across*. It does nothing
    /// where the instruction reads the value, since the reload is live there too,
    /// and the VRegs left without a colour are typically ones read right there. So
    /// `over_budget` says where the trouble is, and the choice is made among the
    /// other values live at those points. Counting live values would miss points
    /// where an instruction takes registers of its own, as `idiv` does.
    ///
    /// The choice covers every such point, so that the next round's overshoot is a
    /// verdict on the program and not on which point this one relieved. Cheapest
    /// first, by Chaitin's ratio: the references, weighted by loop depth, over the
    /// number of uncovered points the value crosses.
    pub(super) fn choose_spills(
        &self,
        interference: &Interference,
        colouring: &Colouring,
    ) -> BTreeSet<usize> {
        let class = colouring.overfull_class();
        let uncoloured: BTreeSet<usize> =
            colouring.over_budget.iter().map(|v| v.0 as usize).collect();
        let ineligible = self.not_spillable();

        // What a spill can remove from each point that did not fit.
        let mut relief: BTreeMap<(usize, usize), BTreeSet<VReg>> = BTreeMap::new();
        for (block, (sched, live)) in self.schedules.iter().zip(&interference.live).enumerate() {
            for (at, inst) in sched.iter().enumerate() {
                let live = &live.live_at[at];
                if !live.iter().any(|v| uncoloured.contains(&v)) {
                    continue;
                }
                let movable = live
                    .iter()
                    .filter(|&v| interference.graph.reg_class[v] == class)
                    .map(|v| VReg(v as u32))
                    .filter(|v| *v != inst.dst && !inst.operands.contains(v))
                    .filter(|v| !ineligible.contains(v))
                    .collect();
                relief.insert((block, at), movable);
            }
        }

        let candidates: BTreeSet<VReg> = relief.values().flatten().copied().collect();
        let references = self.weighted_references(&candidates);
        let mut uncovered: BTreeSet<(usize, usize)> = relief
            .iter()
            .filter(|(_, movable)| !movable.is_empty())
            .map(|(&point, _)| point)
            .collect();
        if trace::enabled_for("regalloc", self.request.func_name) {
            // A point with nothing to take is what ends the loop, so name a few.
            let barren: Vec<String> = relief
                .iter()
                .filter(|(_, movable)| movable.is_empty())
                .take(8)
                .map(|(&(b, i), _)| format!("b{b}[{i}]={:?}", self.schedules[b][i].op))
                .collect();
            tracing::debug!(
                target: "blitz::regalloc",
                "[{}] spill choice: {} uncolourable point(s), {} relievable, {} candidate(s); \
                 nothing to take at [{}]",
                self.request.func_name,
                relief.len(),
                uncovered.len(),
                candidates.len(),
                barren.join(", "),
            );
        }

        let mut chosen = BTreeSet::new();
        while !uncovered.is_empty() {
            let best = candidates
                .iter()
                .filter_map(|v| {
                    let covers = uncovered.iter().filter(|p| relief[p].contains(v)).count() as u64;
                    // Scaled, so that the integer division keeps the order.
                    (covers > 0).then(|| (references[v] * 1024 / covers, *v))
                })
                .min();
            let (_, best) = best.expect("every uncovered point has a candidate");
            chosen.insert(best.0 as usize);
            uncovered.retain(|point| !relief[point].contains(&best));
        }
        chosen
    }

    /// The values a store after the definition would not take out of a register.
    ///
    /// Phi copies on the edges write a block parameter, so a store in the block
    /// would save what the register held before. Only the splitter can move one. A
    /// division's pair holds no register (`Op::result_in_fixed_regs`).
    fn not_spillable(&self) -> BTreeSet<VReg> {
        let params = self.block_params.iter().flatten().map(|v| VReg(v as u32));
        let pairs = self
            .schedules
            .iter()
            .flatten()
            .filter(|inst| inst.op.result_in_fixed_regs())
            .map(|inst| inst.dst);
        params
            .chain(pairs)
            .chain(self.spilled.iter().copied())
            .collect()
    }

    /// What spilling each candidate costs to run: its references, doubled for each
    /// loop around its definition.
    fn weighted_references(&self, candidates: &BTreeSet<VReg>) -> BTreeMap<VReg, u64> {
        let mut references = BTreeMap::new();
        for inst in self.schedules.iter().flatten() {
            for v in inst.operands.iter().chain([&inst.dst]) {
                if candidates.contains(v) {
                    let depth = self.request.loop_depths.get(v).copied().unwrap_or(0);
                    *references.entry(*v).or_insert(0) += 1u64 << depth.min(16);
                }
            }
        }
        references
    }
}
