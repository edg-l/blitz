//! Why a colouring did not fit, for the error message and the traces.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use crate::egraph::extract::VReg;
use crate::ir::op::Op;
use crate::regalloc::AllocRequest;
use crate::regalloc::coloring::ColoringResult;
use crate::regalloc::global_liveness::GlobalLiveness;
use crate::regalloc::interference::{InterferenceGraph, VRegSet};
use crate::regalloc::liveness::LivenessInfo;
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;

use super::Attempt;
use super::colour::{Colouring, clique_around};
use super::graph::Interference;

/// Why the spill loop stopped.
#[derive(Clone, Copy)]
pub(super) enum Stuck {
    Growing,
    NothingToSpill,
    OutOfRounds,
}

impl Stuck {
    fn reason(self) -> &'static str {
        match self {
            Stuck::Growing => {
                "spilling did not reduce it, so every value live at the pressure point is one the \
                 instruction there reads or one no store can move"
            }
            Stuck::NothingToSpill => {
                "nothing live at the pressure point can be spilled: every value there is read by \
                 the instruction, a block parameter, or a result the hardware pins to a register. \
                 A phi seam wider than the register file has this shape, and only the splitter can \
                 relieve it, by routing a parameter through a slot"
            }
            Stuck::OutOfRounds => "the round limit ran out",
        }
    }
}

impl Attempt<'_> {
    pub(super) fn failure_message(
        &self,
        stuck: Stuck,
        round: usize,
        interference: &Interference,
        colouring: &Colouring,
        spillable: usize,
    ) -> String {
        let name = self.request.func_name;
        if trace::enabled_for("regalloc", name) {
            let over = &colouring.over_budget;
            tracing::debug!(
                target: "blitz::regalloc",
                "[{name}] over budget: [{}]", self.definitions(over.iter().copied().take(24)),
            );
        }
        format!(
            "global regalloc: register pressure overshoot for function '{name}' after {round} \
             spill round(s): {} (gpr_overshoot={}, xmm_overshoot={}, over-budget VRegs={} defined \
             by {}, of which spillable={spillable}, spill slots committed={}); {}",
            stuck.reason(),
            colouring.gpr_overshoot,
            colouring.xmm_overshoot,
            colouring.over_budget.len(),
            most_common_definitions(&colouring.over_budget, &self.schedules),
            self.slots.count(),
            self.pressure_peak(interference, colouring),
        )
    }

    /// Traces what a round is about to spill. A round that raises the overshoot is
    /// this choice going wrong.
    pub(super) fn trace_spills(
        &self,
        round: usize,
        colouring: &Colouring,
        chosen: &BTreeSet<usize>,
    ) {
        let name = self.request.func_name;
        if trace::enabled_for("regalloc", name) {
            tracing::debug!(
                target: "blitz::regalloc",
                "[{name}] global spill round {round}: spilling {} VReg(s), gpr_overshoot={}, \
                 xmm_overshoot={}, chose [{}]",
                chosen.len(),
                colouring.gpr_overshoot,
                colouring.xmm_overshoot,
                self.definitions(chosen.iter().map(|&v| VReg(v as u32)).take(16)),
            );
        }
    }

    /// Each VReg with the op that defines it.
    fn definitions(&self, vregs: impl Iterator<Item = VReg>) -> String {
        let ops = defining_ops(&self.schedules);
        let named = vregs.map(|v| match ops.get(&v) {
            Some((_, op)) => format!("v{}={op:?}", v.0),
            None => format!("v{}=no def", v.0),
        });
        named.collect::<Vec<_>>().join(", ")
    }

    /// Where the most values of the overfull class are live at once.
    ///
    /// How many of them the instruction there reads tells too many values in flight
    /// from one instruction that wants more registers than exist.
    fn pressure_peak(&self, interference: &Interference, colouring: &Colouring) -> String {
        let class = colouring.overfull_class();
        let of_class = |v: usize| interference.graph.reg_class[v] == class;
        let mut peak: Option<(usize, usize, &ScheduledInst)> = None;
        for (block, (sched, live)) in self.schedules.iter().zip(&interference.live).enumerate() {
            for (inst, live) in sched.iter().zip(&live.live_at) {
                let count = live.iter().filter(|&v| of_class(v)).count();
                if peak.is_none_or(|(most, ..)| count > most) {
                    peak = Some((count, block, inst));
                }
            }
        }
        let Some((count, block, inst)) = peak else {
            return "no instructions".to_string();
        };
        let read = inst.operands.iter().filter(|v| of_class(v.0 as usize));
        format!(
            "peak {count} {class:?} value(s) live at block {block}'s {:?}, which reads {} of them \
             as its own operands ({} operands in total)",
            inst.op,
            read.count(),
            inst.operands.len(),
        )
    }
}

/// The op that defines each VReg, and its block.
fn defining_ops(schedules: &[Vec<ScheduledInst>]) -> BTreeMap<VReg, (usize, &Op)> {
    let mut ops = BTreeMap::new();
    for (block, sched) in schedules.iter().enumerate() {
        for inst in sched {
            ops.entry(inst.dst).or_insert((block, &inst.op));
        }
    }
    ops
}

/// An op's name without its payload: `Pure(Iconst(5, I32))` reads as
/// `Pure(Iconst)`.
pub(super) fn op_kind(op: &Op) -> String {
    let debug = format!("{op:?}");
    let word = |s: &str| -> String {
        s.chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect()
    };
    match debug.split_once('(') {
        Some((family, variant)) => format!("{family}({})", word(variant)),
        None => word(&debug),
    }
}

/// The three kinds of op that define the most of `vregs`, with counts.
///
/// `Pure(BlockParam)x21` is a wall of block parameters, which only the splitter can
/// relieve.
pub(super) fn most_common_definitions(vregs: &[VReg], schedules: &[Vec<ScheduledInst>]) -> String {
    if vregs.is_empty() {
        return "nothing".to_string();
    }
    let ops = defining_ops(schedules);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for v in vregs {
        let kind = ops
            .get(v)
            .map_or("NoDef".to_string(), |(_, op)| op_kind(op));
        *counts.entry(kind).or_default() += 1;
    }
    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let top = ranked.iter().take(3).map(|(kind, n)| format!("{kind}x{n}"));
    top.collect::<Vec<_>>().join(", ")
}

/// Every VReg that got a colour no register has, with what defines it, the colours
/// around it and a clique it is in.
///
/// The clique is what tells the causes apart. One larger than the budget means no
/// colouring exists. Neighbours holding every colour need not conflict with each
/// other, and then the order of colouring is the suspect.
pub(super) fn overshoot(
    schedules: &[Vec<ScheduledInst>],
    graph: &InterferenceGraph,
    fixed: &BTreeMap<usize, u32>,
    coloring: &ColoringResult,
    budget: impl Fn(usize) -> u32,
) -> String {
    let ops = defining_ops(schedules);
    let definition = |v: usize| match ops.get(&VReg(v as u32)) {
        Some((block, op)) => format!("b{block} {op:?}"),
        None => "<phantom>".to_string(),
    };
    let mut out = String::new();
    for (vreg, &colour) in coloring.colors.iter().enumerate() {
        if colour < budget(vreg) {
            continue;
        }
        let class = graph.reg_class[vreg];
        let around: BTreeSet<u32> = graph.adj[vreg]
            .iter()
            .filter(|&n| graph.reg_class[n] == class)
            .map(|n| coloring.colors[n])
            .collect();
        let clique = clique_around(graph, vreg);
        let members = clique.iter().map(|&m| format!("v{m}={}", definition(m)));
        writeln!(
            out,
            "  v{vreg} {class:?} color={colour} precolored={} degree={} clique>={} [{}] \
             neighbor_colors={around:?} def={}",
            fixed.contains_key(&vreg),
            graph.adj[vreg].len(),
            clique.len(),
            members.collect::<Vec<_>>().join(", "),
            definition(vreg),
        )
        .unwrap();
    }
    out
}

/// Traces the liveness the graph is built from. Two values that share a register
/// are values no block here shows live at once, so this is where a missing
/// interference is read off.
pub(super) fn trace_liveness(
    request: &AllocRequest,
    schedules: &[Vec<ScheduledInst>],
    block_params: &[VRegSet],
    liveness: &GlobalLiveness,
    live: &[LivenessInfo],
) {
    let list = |set: &VRegSet| format!("{:?}", set.iter().collect::<Vec<_>>());
    for (block, sched) in schedules.iter().enumerate() {
        tracing::debug!(
            target: "blitz::liveness",
            "[{}] block {block}: succs={:?} live_in={} live_out={} params={}\n{}",
            request.func_name,
            request.cfg_succs[block],
            list(&liveness.live_in[block]),
            list(&liveness.live_out[block]),
            list(&block_params[block]),
            trace::format_liveness(sched, &live[block].live_at, &liveness.live_out[block]),
        );
    }
}
