//! The interference graph of a whole function.

use std::collections::{BTreeMap, BTreeSet};

use crate::compile::barrier::terminator_uses;
use crate::egraph::extract::VReg;
use crate::ir::op::{Op, PureOp};
use crate::regalloc::coloring::allocatable_order;
use crate::regalloc::global_liveness::compute_global_liveness_excluding;
use crate::regalloc::interference::{
    InterferenceGraph, VRegSet, build_interference_into, clobber_exempt_operands,
    instruction_clobbers, result_avoids_clobbers,
};
use crate::regalloc::liveness::{LivenessInfo, compute_liveness_excluding};
use crate::regalloc::{AllocRequest, build_vreg_classes_from_all_blocks, first_unused_vreg};
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;
use crate::x86::abi::{ArgLoc, CALLER_SAVED_GPR, CALLER_SAVED_XMM, marker_is_entry_resident};
use crate::x86::reg::{Reg, RegClass};

use super::report;

/// Which values cannot share a register, and the liveness that says so.
pub(super) struct Interference {
    pub graph: InterferenceGraph,
    /// The liveness of each block.
    pub live: Vec<LivenessInfo>,
}

impl Interference {
    /// Builds the graph of `schedules`, which name VRegs as `block_params` does.
    ///
    /// The VRegs in `in_slots` hold no register anywhere.
    pub(super) fn build(
        request: &AllocRequest,
        schedules: &[Vec<ScheduledInst>],
        block_params: &[VRegSet],
        in_slots: &VRegSet,
    ) -> Self {
        let liveness = compute_global_liveness_excluding(
            schedules,
            request.cfg_succs,
            &terminator_uses(schedules),
            block_params,
            in_slots,
        );
        let live: Vec<LivenessInfo> = schedules
            .iter()
            .zip(&liveness.live_out)
            .map(|(sched, live_out)| compute_liveness_excluding(sched, live_out, in_slots))
            .collect();
        if trace::enabled_for("liveness", request.func_name) {
            report::trace_liveness(request, schedules, block_params, &liveness, &live);
        }

        // A value live through every block it is in appears in no instruction.
        let boundaries = || liveness.live_in.iter().chain(&liveness.live_out);
        let live_through = boundaries().flatten().max().map_or(0, |v| v + 1);
        let mut graph = InterferenceGraph::new(
            live_through.max(first_unused_vreg(schedules) as usize),
            &build_vreg_classes_from_all_blocks(schedules),
        );
        for (sched, live) in schedules.iter().zip(&live) {
            build_interference_into(&mut graph, live, sched);
        }
        // What the phi copies on an edge read and write, which no instruction shows.
        for set in boundaries() {
            graph.add_clique(set);
        }
        for (sched, params) in schedules.iter().zip(block_params) {
            add_param_interferences(&mut graph, sched, params, request.arg_locs);
        }
        Interference { graph, live }
    }

    /// Adds a node for each register an instruction overwrites, with an edge to
    /// every value that cannot be in it there. Returns the colour of each node.
    pub(super) fn add_clobber_phantoms(
        &mut self,
        schedules: &[Vec<ScheduledInst>],
        uses_frame_pointer: bool,
    ) -> BTreeMap<usize, u32> {
        let sources: [(RegClass, ClobbersOf); 3] = [
            (RegClass::GPR, |op| call_clobbers(op, &CALLER_SAVED_GPR)),
            (RegClass::XMM, |op| call_clobbers(op, &CALLER_SAVED_XMM)),
            (RegClass::GPR, instruction_clobbers),
        ];
        let mut phantoms = BTreeMap::new();
        for (class, clobbers_of) in sources {
            let order = allocatable_order(class, uses_frame_pointer);
            for (sched, live) in schedules.iter().zip(&self.live) {
                for (i, inst) in sched.iter().enumerate() {
                    let clobbered = clobbers_of(&inst.op);
                    if clobbered.is_empty() {
                        continue;
                    }
                    let kept_out = kept_out_at(&self.graph, class, inst, live, i);
                    if kept_out.is_empty() {
                        continue;
                    }
                    for reg in clobbered {
                        // The scratch register is clobbered and never allocated.
                        let Some(colour) = order.iter().position(|r| r == reg) else {
                            continue;
                        };
                        let phantom = self.graph.add_node(class);
                        phantoms.insert(phantom, colour as u32);
                        for &vreg in &kept_out {
                            self.graph.add_edge(phantom, vreg);
                        }
                    }
                }
            }
        }
        phantoms
    }
}

type ClobbersOf = fn(&Op) -> &'static [Reg];

fn call_clobbers(op: &Op, caller_saved: &'static [Reg]) -> &'static [Reg] {
    if op.is_call() { caller_saved } else { &[] }
}

/// The values of `class` that may not sit in a register `inst` overwrites.
///
/// Those are the ones live before it, less the operands it reads out of such a
/// register on purpose, and its own result where the overwriting comes last.
fn kept_out_at(
    graph: &InterferenceGraph,
    class: RegClass,
    inst: &ScheduledInst,
    live: &LivenessInfo,
    at: usize,
) -> Vec<usize> {
    let consumed = clobber_exempt_operands(inst, live.live_after(at));
    let result = result_avoids_clobbers(&inst.op).then_some(inst.dst.0 as usize);
    live.live_at[at]
        .iter()
        .chain(result)
        .filter(|&v| graph.reg_class[v] == class && !consumed.contains(&v))
        .collect()
}

/// Adds the interferences of one block's parameters that its instructions do not
/// show.
///
/// Every parameter holds its register before the first instruction runs: phi
/// copies on the edge wrote a block parameter, and the caller a function
/// parameter. The marker only names the value, and the scheduler puts it wherever
/// the dependence order allows. So the parameters interfere with each other, used
/// or not, and with everything the block names up to its last marker. A value that
/// lives and dies ahead of a marker would otherwise look free to take that
/// parameter's register, and overwrite it.
fn add_param_interferences(
    graph: &mut InterferenceGraph,
    sched: &[ScheduledInst],
    block_params: &VRegSet,
    arg_locs: &[ArgLoc],
) {
    // A parameter passed on the stack is not resident. Its marker is the load.
    let resident = |inst: &ScheduledInst| marker_is_entry_resident(&inst.op, arg_locs);
    // Only its marker states a function parameter. `block_params` has the others.
    let function_params = sched
        .iter()
        .filter(|inst| matches!(inst.op, Op::Pure(PureOp::Param(..))) && resident(inst))
        .map(|inst| inst.dst.0 as usize);
    let params: VRegSet = block_params.iter().chain(function_params).collect();
    if params.is_empty() {
        return;
    }
    graph.add_clique(&params);

    let Some(last_marker) = sched.iter().rposition(|inst| inst.op.is_param_marker()) else {
        return;
    };
    let named: BTreeSet<VReg> = sched[..=last_marker]
        .iter()
        .flat_map(|inst| {
            let defines = !resident(inst) && !inst.op.has_no_result();
            let dst = defines.then_some(inst.dst);
            dst.into_iter().chain(inst.operands.iter().copied())
        })
        .collect();
    for param in &params {
        for other in &named {
            graph.add_edge_in_class(param, other.0 as usize);
        }
    }
}
