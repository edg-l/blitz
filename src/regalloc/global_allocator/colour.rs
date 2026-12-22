//! Colouring the graph, and what did not fit.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::regalloc::coloring::{
    ColoringResult, allocatable_order, available_colors, greedy_color, mcs_ordering,
};
use crate::regalloc::interference::InterferenceGraph;
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;
use crate::x86::reg::{Reg, RegClass};

use super::copies::two_address_hints;
use super::report;

/// The registers one colouring gave out.
pub(super) struct Colouring {
    /// Holds the VRegs the schedules name, and no phantom.
    pub registers: BTreeMap<VReg, Reg>,
    /// How many more registers of each class the colouring wanted than exist.
    pub gpr_overshoot: u32,
    pub xmm_overshoot: u32,
    /// The VRegs that got no register.
    pub over_budget: Vec<VReg>,
    /// A clique around each of those: the values that together left it none. One
    /// that was never merged has no merge of its own to take back, only theirs.
    pub conflict: Vec<VReg>,
}

impl Colouring {
    pub(super) fn fits(&self) -> bool {
        self.gpr_overshoot == 0 && self.xmm_overshoot == 0
    }
}

/// Colours `graph`, whose nodes are the VRegs of `schedules` and the clobber
/// phantoms. `fixed` holds the colours decided beforehand.
pub(super) fn colour(
    schedules: &[Vec<ScheduledInst>],
    graph: &InterferenceGraph,
    fixed: &BTreeMap<usize, u32>,
    uses_frame_pointer: bool,
) -> Colouring {
    let budget = |vreg: usize| available_colors(graph.reg_class[vreg], uses_frame_pointer);
    let coloring = best_coloring(schedules, graph, fixed, budget);

    let overshoot = |class: RegClass| {
        let in_class = |&(vreg, _): &(usize, &u32)| graph.reg_class[vreg] == class;
        let colours = coloring.colors.iter().enumerate().filter(in_class);
        let used = colours.map(|(_, &colour)| colour + 1).max().unwrap_or(0);
        used.saturating_sub(available_colors(class, uses_frame_pointer))
    };
    let (gpr_overshoot, xmm_overshoot) = (overshoot(RegClass::GPR), overshoot(RegClass::XMM));
    if (gpr_overshoot > 0 || xmm_overshoot > 0) && trace::is_enabled("split") {
        tracing::debug!(
            target: "blitz::split",
            "allocator disagrees with the splitter: gpr_overshoot={gpr_overshoot}, \
             xmm_overshoot={xmm_overshoot}\n{}",
            report::overshoot(schedules, graph, fixed, &coloring, budget),
        );
    }

    let gprs = allocatable_order(RegClass::GPR, uses_frame_pointer);
    let xmms = allocatable_order(RegClass::XMM, uses_frame_pointer);
    let named: BTreeSet<VReg> = schedules
        .iter()
        .flatten()
        .flat_map(|inst| inst.operands.iter().chain([&inst.dst]).copied())
        .collect();
    let mut registers = BTreeMap::new();
    let mut over_budget = Vec::new();
    for vreg in named {
        let idx = vreg.0 as usize;
        let colour = coloring.colors[idx];
        let order = match graph.reg_class[idx] {
            RegClass::GPR => &gprs[..],
            RegClass::XMM => &xmms[..],
            // The comparison leaves its flags where the consumer reads them, so
            // they need no register.
            RegClass::Flags => &[],
        };
        if let Some(&reg) = order.get(colour as usize) {
            registers.insert(vreg, reg);
        }
        if colour >= budget(idx) && !fixed.contains_key(&idx) {
            over_budget.push(vreg);
        }
    }
    let conflict: BTreeSet<usize> = over_budget
        .iter()
        .flat_map(|vreg| clique_around(graph, vreg.0 as usize))
        .collect();
    Colouring {
        registers,
        gpr_overshoot,
        xmm_overshoot,
        over_budget,
        conflict: conflict.into_iter().map(|v| VReg(v as u32)).collect(),
    }
}

/// Colours in reverse maximum-cardinality order, and in order of descending degree
/// where that does not fit.
///
/// The first is optimal on a chordal graph, which one block's is. A function's is
/// not always: a value live through several blocks interferes with values that never
/// coexist. The first order can then miss a colouring that exists, typically with
/// one VReg of very high degree left over.
fn best_coloring(
    schedules: &[Vec<ScheduledInst>],
    graph: &InterferenceGraph,
    fixed: &BTreeMap<usize, u32>,
    budget: impl Fn(usize) -> u32,
) -> ColoringResult {
    let hints = two_address_hints(schedules);
    let coloring = greedy_color(graph, &mcs_ordering(graph), fixed, &hints);
    let mut colours = coloring.colors.iter().enumerate();
    if colours.all(|(vreg, &colour)| colour < budget(vreg)) {
        return coloring;
    }
    let mut by_degree: Vec<usize> = (0..graph.num_vregs).collect();
    by_degree.sort_by_key(|&v| Reverse(graph.adj[v].len()));
    // `greedy_color` walks its ordering from the back.
    by_degree.reverse();
    let retry = greedy_color(graph, &by_degree, fixed, &hints);
    if retry.chromatic_number < coloring.chromatic_number {
        retry
    } else {
        coloring
    }
}

/// A clique containing `vreg`, built from its neighbours of highest degree.
///
/// Not the largest, which is NP-hard to find. One larger than the budget still
/// proves that no colouring exists.
pub(super) fn clique_around(graph: &InterferenceGraph, vreg: usize) -> Vec<usize> {
    let same_class = |&n: &usize| graph.reg_class[n] == graph.reg_class[vreg];
    let mut candidates: Vec<usize> = graph.adj[vreg].iter().filter(same_class).collect();
    candidates.sort_by_key(|&n| Reverse(graph.adj[n].len()));
    let mut clique = vec![vreg];
    for candidate in candidates {
        if clique.iter().all(|&m| graph.adj[candidate].contains(m)) {
            clique.push(candidate);
        }
    }
    clique
}
