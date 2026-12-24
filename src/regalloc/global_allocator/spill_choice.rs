//! Which values a round of the spill loop takes out of the register file.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::op::{Op, PureOp};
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

/// A point that did not fit, and the values a spill can remove from it.
struct Relief {
    block: usize,
    at: usize,
    movable: Vec<VReg>,
}

/// A value that may be spilled.
struct Candidate {
    references: u64,
    /// The points it can be removed from, as indices.
    points: Vec<usize>,
    /// How many of those no chosen value covers.
    uncovered: u64,
}

/// Chooses values, by index, until each point that offers any has lost one. The next is
/// always the one with the fewest `references` for each point it still covers.
fn cheapest_cover(relief: &[Relief], references: &BTreeMap<VReg, u64>) -> BTreeSet<usize> {
    let mut candidates: BTreeMap<VReg, Candidate> = BTreeMap::new();
    for (point, at) in relief.iter().enumerate() {
        for &v in &at.movable {
            let candidate = candidates.entry(v).or_insert_with(|| Candidate {
                references: references[&v],
                points: Vec::new(),
                uncovered: 0,
            });
            candidate.points.push(point);
            candidate.uncovered += 1;
        }
    }

    let mut covered = vec![false; relief.len()];
    let mut chosen = BTreeSet::new();
    loop {
        // The references are scaled, so that the integer division keeps the order.
        let best = candidates
            .iter()
            .filter(|(_, c)| c.uncovered > 0)
            .min_by_key(|(v, c)| (c.references * 1024 / c.uncovered, **v));
        let Some((&best, _)) = best else {
            return chosen;
        };
        chosen.insert(best.0 as usize);
        let points = candidates.remove(&best).expect("it was just found").points;
        for point in points {
            if std::mem::replace(&mut covered[point], true) {
                continue;
            }
            for v in relief[point].movable.iter().filter(|v| **v != best) {
                let other = candidates.get_mut(v);
                // A chosen one covers this point, which would then be covered already.
                other.expect("not chosen yet").uncovered -= 1;
            }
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
    ///
    /// Where nothing can be taken from any such point, the values without a colour
    /// go themselves. A value live in many places can find each register taken by a
    /// different neighbour with no point short of registers, and moving the
    /// neighbours one point at a time does not end.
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
        let mut relief: Vec<Relief> = Vec::new();
        for (block, (sched, live)) in self.schedules.iter().zip(&interference.live).enumerate() {
            for (at, inst) in sched.iter().enumerate() {
                let live = &live.live_at[at];
                if !live.iter().any(|v| uncoloured.contains(&v)) {
                    continue;
                }
                let movable: Vec<VReg> = live
                    .iter()
                    .filter(|&v| interference.graph.reg_class[v] == class)
                    .map(|v| VReg(v as u32))
                    .filter(|v| *v != inst.dst && !inst.operands.contains(v))
                    .filter(|v| !ineligible.contains(v))
                    .collect();
                relief.push(Relief { block, at, movable });
            }
        }

        let candidates: BTreeSet<VReg> = relief.iter().flat_map(|p| &p.movable).copied().collect();
        if trace::enabled_for("regalloc", self.request.func_name) {
            // A point with nothing to take is what ends the loop, so name a few.
            let barren: Vec<String> = relief
                .iter()
                .filter(|p| p.movable.is_empty())
                .map(|p| {
                    format!(
                        "b{}[{}]={:?}",
                        p.block, p.at, self.schedules[p.block][p.at].op
                    )
                })
                .collect();
            tracing::debug!(
                target: "blitz::regalloc",
                "[{}] spill choice: {} uncolourable point(s), {} relievable, {} candidate(s); \
                 nothing to take at [{}]",
                self.request.func_name,
                relief.len(),
                relief.len() - barren.len(),
                candidates.len(),
                barren[..barren.len().min(8)].join(", "),
            );
        }

        let mut chosen = cheapest_cover(&relief, &self.weighted_references(&candidates));
        if chosen.is_empty() {
            let unmarked = self.unmarked_params();
            let pairs: BTreeSet<VReg> = self.pairs().collect();
            chosen = uncoloured
                .into_iter()
                .filter(|&v| interference.graph.reg_class[v] == class)
                .map(|v| VReg(v as u32))
                .filter(|v| !self.spilled.contains(v) && !unmarked.contains(v))
                .filter(|v| !pairs.contains(v))
                .map(|v| v.0 as usize)
                .collect();
        }
        chosen
    }

    /// The values not worth taking from a point that did not fit, or not possible to.
    ///
    /// A block parameter needs its register at the block's entry even with a store
    /// right after, and the splitter places that store better.
    fn not_spillable(&self) -> BTreeSet<VReg> {
        let params = self.block_params.iter().flatten().map(|v| VReg(v as u32));
        params
            .chain(self.pairs())
            .chain(self.spilled.iter().copied())
            .collect()
    }

    /// The pairs of a value and the flags, or of a division's two results. Only the
    /// projections right behind the instruction take one apart, and its store would go behind
    /// those.
    fn pairs(&self) -> impl Iterator<Item = VReg> + '_ {
        let insts = self.schedules.iter().flatten();
        insts
            .filter(|inst| matches!(inst.op, Op::Pure(PureOp::Proj0 | PureOp::Proj1)))
            .map(|inst| inst.operands[0])
    }

    /// The block parameters some block takes without a marker in its schedule. The
    /// phi copies on the edges write a parameter, and the marker is where its store
    /// goes. Without one the slot would keep an older value.
    fn unmarked_params(&self) -> BTreeSet<VReg> {
        let mut unmarked = BTreeSet::new();
        for (sched, params) in self.schedules.iter().zip(&self.block_params) {
            let marked: BTreeSet<VReg> = sched
                .iter()
                .filter(|inst| inst.op.is_param_marker())
                .map(|inst| inst.dst)
                .collect();
            let params = params.iter().map(|v| VReg(v as u32));
            unmarked.extend(params.filter(|v| !marked.contains(v)));
        }
        unmarked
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
