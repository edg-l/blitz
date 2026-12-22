//! The values an ABI or an instruction's encoding wants in one register.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::op::{MachOp, Op};
use crate::regalloc::AllocRequest;
use crate::regalloc::coalesce::CoalesceAliases;
use crate::regalloc::coloring::allocatable_order;
use crate::regalloc::interference::{InterferenceGraph, resolve_precoloring_conflicts};
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::reg::Reg;

/// The register each pinned VReg wants, by VReg index.
///
/// A pin is a preference. Lowering emits a move for each one that is dropped: at
/// the entry for a parameter, at the call for an argument, before the shift for a
/// count.
///
/// A division pins nothing. Its lowering moves the dividend into RAX and the
/// results out of RAX and RDX, and two quotients live at once cannot both have RAX.
pub(super) struct Pins {
    registers: BTreeMap<usize, Reg>,
    /// Which of them are parameters of the function.
    params: BTreeSet<usize>,
}

impl Pins {
    /// Collects the pins of `schedules`. `aliases` takes the names in `request` to
    /// the ones `schedules` uses.
    ///
    /// A VReg wanted in two registers keeps the first: its place as a parameter,
    /// then as a shift count, then as a call's argument or result.
    pub(super) fn new(
        request: &AllocRequest,
        schedules: &[Vec<ScheduledInst>],
        aliases: &CoalesceAliases,
    ) -> Self {
        let renamed = |pins: &[(VReg, Reg)]| -> Vec<(VReg, Reg)> {
            let rename = |&(vreg, reg): &(VReg, Reg)| (aliases.resolve(vreg), reg);
            pins.iter().map(rename).collect()
        };
        let params = renamed(request.param_vregs);
        let shift_counts = schedules.iter().flatten().filter_map(|inst| match inst.op {
            Op::Mach(MachOp::X86Shl | MachOp::X86Shr | MachOp::X86Sar) => {
                Some((*inst.operands.get(1)?, Reg::RCX))
            }
            _ => None,
        });
        let calls = renamed(request.call_arg_precolors);

        let mut registers = BTreeMap::new();
        for (vreg, reg) in params.iter().copied().chain(shift_counts).chain(calls) {
            registers.entry(vreg.0 as usize).or_insert(reg);
        }
        Pins {
            registers,
            params: params.iter().map(|(v, _)| v.0 as usize).collect(),
        }
    }

    pub(super) fn registers(&self) -> &BTreeMap<usize, Reg> {
        &self.registers
    }

    /// The colours to fix before colouring: `phantoms`, and the pins that agree with
    /// them and with each other. Also returns the parameters whose pin was dropped,
    /// with the register each arrives in.
    pub(super) fn into_colours(
        self,
        graph: &InterferenceGraph,
        phantoms: BTreeMap<usize, u32>,
        uses_frame_pointer: bool,
    ) -> (BTreeMap<usize, u32>, Vec<(VReg, Reg)>) {
        let mut colours: BTreeMap<usize, u32> = self
            .registers
            .iter()
            .filter_map(|(&vreg, reg)| {
                let order = allocatable_order(reg.reg_class(), uses_frame_pointer);
                Some((vreg, order.iter().position(|r| r == reg)? as u32))
            })
            .collect();
        let mut dropped = Vec::new();
        // The register is overwritten while the value is live. This holds for a
        // division's registers as it does for a call's.
        for (&phantom, &taken) in &phantoms {
            colours.retain(|&vreg, &mut colour| {
                let keep = colour != taken || !graph.adj[phantom].contains(vreg);
                if !keep {
                    dropped.push(vreg);
                }
                keep
            });
        }
        for vreg in resolve_precoloring_conflicts(&colours, graph, &self.params) {
            colours.remove(&vreg);
            dropped.push(vreg);
        }
        colours.extend(phantoms);

        let dropped_params = dropped
            .into_iter()
            .filter(|vreg| self.params.contains(vreg))
            .map(|vreg| (VReg(vreg as u32), self.registers[&vreg]))
            .collect();
        (colours, dropped_params)
    }
}
