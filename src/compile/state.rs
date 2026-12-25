//! What the machine-level phases share about the function they are compiling.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::cost::CostModel;
use crate::egraph::egraph::EGraph;
use crate::egraph::extract::{ClassVRegMap, ExtractionResult, VReg};
use crate::ir::function::Function;
use crate::ir::types::Type;
use crate::regalloc::{Allocation, SlotAllocator};
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{ArgLoc, FrameLayout};

use super::ir_passes::{BlockParamClasses, LinearFunction};
use super::split::BlockParamSlotMap;
use super::{CompileError, CompileOptions};

/// One function between linearization and emission.
///
/// The borrowed half is settled: no phase after linearization changes the CFG,
/// the e-graph or the extraction. The owned half is what ordering, splitting and
/// allocation rewrite.
pub(super) struct FnState<'a> {
    pub func: &'a Function,
    pub egraph: &'a EGraph,
    pub opts: &'a CompileOptions,
    pub extraction: &'a ExtractionResult,
    pub block_param_map: &'a BlockParamClasses,
    pub cost_model: CostModel,
    /// Whether RBP points at the frame, and so holds no value.
    pub frame_pointer: bool,
    /// Where the ABI puts each parameter of this function.
    pub arg_locs: Vec<ArgLoc>,

    /// Each block's instructions in emission order, by block index.
    pub schedules: Vec<Vec<ScheduledInst>>,
    pub class_to_vreg: ClassVRegMap,
    /// The type of every VReg. Lowering sizes instructions by it.
    pub vreg_types: BTreeMap<VReg, Type>,
    /// The one source of new VReg numbers.
    pub next_vreg: u32,
    /// The one source of frame slots.
    pub slots: SlotAllocator,
    /// Block parameters that live in a frame slot, so that predecessors store
    /// into it instead of copying to a register.
    pub slot_params: BlockParamSlotMap,
    /// Terminator arguments that wait in a slot of their own until their edge is taken,
    /// by block index and argument number.
    pub parked_args: BTreeMap<(usize, u32), i64>,
}

impl<'a> FnState<'a> {
    /// Takes over a linearized function, with its blocks not yet scheduled.
    pub(super) fn new(
        func: &'a Function,
        egraph: &'a EGraph,
        opts: &'a CompileOptions,
        linear: &'a LinearFunction,
        schedules: Vec<Vec<ScheduledInst>>,
    ) -> Self {
        FnState {
            func,
            egraph,
            opts,
            extraction: &linear.extraction,
            block_param_map: &linear.block_param_map,
            cost_model: CostModel::new(),
            frame_pointer: opts.force_frame_pointer
                || func.moves_stack()
                || func.machine_code.iter().any(|code| code.uses_stack),
            arg_locs: func.conv.assign_args(&func.param_types),
            schedules,
            class_to_vreg: linear.lin.class_to_vreg.clone(),
            vreg_types: linear.lin.vreg_types.clone(),
            next_vreg: linear.lin.next_vreg,
            slots: SlotAllocator::new(),
            slot_params: BlockParamSlotMap::new(),
            parked_args: BTreeMap::new(),
        }
    }

    pub(super) fn fresh_vreg(&mut self) -> VReg {
        let vreg = VReg(self.next_vreg);
        self.next_vreg += 1;
        vreg
    }
}

/// The allocated function, as lowering to machine instructions reads it.
pub(super) struct LowerCtx<'a> {
    pub st: &'a FnState<'a>,
    pub regs: &'a Allocation,
    pub frame: &'a FrameLayout,
    /// The parameters that stay in their ABI registers.
    pub param_vregs: BTreeSet<VReg>,
    /// The blocks where a multiply takes its shorter form ([`super::latency`]).
    pub latency_bound: BTreeSet<usize>,
}

impl LowerCtx<'_> {
    /// An error in lowering this function.
    pub(super) fn error(&self, phase: &str, message: impl Into<String>) -> CompileError {
        CompileError::new(phase, &self.st.func.name, message)
    }
}
