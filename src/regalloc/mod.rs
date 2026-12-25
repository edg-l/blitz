pub mod coalesce;
pub mod coloring;
pub mod fast;
pub(crate) mod global_allocator;
pub mod global_liveness;
pub mod interference;
pub mod liveness;
pub mod slots;
pub mod spill;
pub mod vregset;

/// The VRegs the CFG passes as call arguments, by ABI position.
///
/// `on_stack` is what may sit in a frame slot at the call, since a push reads
/// memory; a VReg also passed at a register position is left out of it.
/// `in_reg` is kept beside it because coalescing can give a stack-position
/// VReg and a register-position one a single name, and that name must then
/// stay in a register.
#[derive(Debug, Default, Clone)]
pub struct CallArgVRegs {
    pub on_stack: std::collections::BTreeSet<crate::egraph::extract::VReg>,
    pub in_reg: std::collections::BTreeSet<crate::egraph::extract::VReg>,
}

pub use global_allocator::{MAX_GLOBAL_SPILL_ROUNDS, allocate_global};
pub use interference::VRegSet;
pub use slots::{SlotAllocator, SlotOwner};
pub use vregset::VRegBitSet;

use coloring::RegisterFile;
use interference::clobbered_registers;
use std::collections::BTreeMap;

use coalesce::CoalesceAliases;

use crate::egraph::extract::VReg;
use crate::ir::op::{Op, PureOp};
use crate::ir::types::Type;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{ArgLoc, SCRATCH_GPR};
use crate::x86::reg::{Reg, RegClass, RegSet};

/// Where one VReg lives once allocation has finished.
///
/// A register is not the only answer an allocator has to be able to give. The
/// splitter already routes a block parameter through a frame slot -- a parameter
/// no phi copy can write to a register, because there is no register to write --
/// and an allocator that spills by default keeps every value in one. Naming both
/// answers lets a value in a slot be a value like any other, and leaves "no
/// place at all" to mean an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Assignment {
    /// In a physical register for its whole live range.
    Reg(Reg),
    /// In a frame slot, addressed as `spill_offset + slot * 8`. Every read
    /// materializes it and every write stores it back.
    Slot(u32),
}

impl Assignment {
    /// The register this names, or `None` when it names a slot.
    pub fn reg(self) -> Option<Reg> {
        match self {
            Assignment::Reg(r) => Some(r),
            Assignment::Slot(_) => None,
        }
    }

    /// The slot this names, or `None` when it names a register.
    pub fn slot(self) -> Option<u32> {
        match self {
            Assignment::Slot(s) => Some(s),
            Assignment::Reg(_) => None,
        }
    }
}

/// What an allocator reads about the function it allocates.
///
/// The schedules carry the operands of every effectful op and terminator
/// (`compile::order::attach_effectful_operands`), so liveness is read off them
/// alone.
#[derive(Clone, Copy)]
pub struct AllocRequest<'a> {
    pub func_name: &'a str,
    /// Each block's instructions in emission order, by block index.
    pub schedules: &'a [Vec<ScheduledInst>],
    pub cfg_succs: &'a [smallvec::SmallVec<[usize; 2]>],
    /// Whether each block's terminator itself reads what `Op::TerminatorArgs` names, as a
    /// `Ret` and a `Switch` do. The copies on the edges of any other read it.
    pub terminator_reads: &'a [bool],
    /// Whether a call in the function can return again after what follows it has run, as
    /// `setjmp` does.
    pub calls_returning_twice: bool,
    /// The parameters pinned to the register the ABI passes them in.
    pub param_vregs: &'a [(VReg, Reg)],
    /// Where the ABI puts each parameter.
    pub arg_locs: &'a [ArgLoc],
    /// The register each call argument and result is pinned to, from
    /// `compile::precolor`.
    pub call_arg_precolors: &'a [(VReg, Reg)],
    pub call_args: &'a CallArgVRegs,
    /// The block parameters of each block. The edges' phi copies write them, so
    /// no instruction defines them.
    pub block_params: &'a [VRegSet],
    /// The copies coalescing may remove, as `(source, destination)`.
    pub copy_pairs: &'a [(VReg, VReg)],
    /// How deep in loops each VReg is defined. Absent means outside every loop.
    pub loop_depths: &'a BTreeMap<VReg, u32>,
    pub registers: RegisterFile,
}

/// The result of register allocation for one function.
pub struct Allocation {
    /// Final instruction lists, one `Vec<ScheduledInst>` per block (same block
    /// order as the input `block_schedules`).
    pub per_block_insts: Vec<Vec<ScheduledInst>>,
    /// Where every VReg in the function lives: a register, or a frame slot.
    pub assignment: BTreeMap<VReg, Assignment>,
    /// Callee-saved registers that were actually assigned and must be preserved
    /// in the function prologue/epilogue.
    pub callee_saved_used: Vec<Reg>,
    /// Function parameter VRegs whose ABI precoloring was dropped because they
    /// are live across a call that clobbers their ABI register. The lowering must
    /// emit a mov from the ABI register to the allocated register at function
    /// entry for each entry here.
    pub unprecolored_params: Vec<(VReg, Reg)>,
    /// The names coalescing took away. A VReg it merged has no entry in
    /// `assignment`, and the class map still says the old name, so a lookup from a
    /// class resolves through this first.
    pub coalesce_aliases: CoalesceAliases,
}

/// The registers a function overwrites and has to give back, in order: those `assigned` to
/// its values, and those its instructions take, such as a call to a function that saves
/// fewer. The scratch register is one wherever it has to be given back at all, since
/// lowering writes it without asking.
fn callee_saved_used(
    registers: RegisterFile,
    assigned: impl Iterator<Item = Reg>,
    schedules: &[Vec<ScheduledInst>],
) -> Vec<Reg> {
    let mut used: RegSet = assigned.chain([SCRATCH_GPR]).collect();
    for inst in schedules.iter().flatten() {
        used = used.union(clobbered_registers(&inst.op));
    }
    let given_back = registers.conv.gives_back(registers.sse);
    used.iter()
        .filter(|&reg| given_back.contains(reg))
        .collect()
}

impl Allocation {
    /// The register `vreg` lives in, if it lives in one.
    pub fn reg(&self, vreg: VReg) -> Option<Reg> {
        self.assignment
            .get(&vreg)
            .copied()
            .and_then(Assignment::reg)
    }

    /// The frame slot `vreg` lives in, if it lives in one.
    pub fn slot(&self, vreg: VReg) -> Option<u32> {
        self.assignment
            .get(&vreg)
            .copied()
            .and_then(Assignment::slot)
    }
}

/// Returns the register class of `v`. `build_vreg_classes_from_insts` gives every
/// VReg the schedules name a class, so one the map lacks is in no schedule yet:
/// it is `GPR`, the class that function falls back to.
pub(crate) fn class_of(classes: &BTreeMap<VReg, RegClass>, v: VReg) -> RegClass {
    classes.get(&v).copied().unwrap_or(RegClass::GPR)
}

/// How many bytes a VReg needs in a frame slot.
///
/// One cell for everything a general-purpose register or the low half of an XMM
/// register holds, two for a `V128`. A VReg with no type gets one cell, which is
/// what every spill that predates a vector value needs; a sixteen-byte one is
/// always stated, because `compile::linearize` types the load that
/// produced it and each pass that mints a reload of one carries that type over.
pub fn slot_bytes(vreg: VReg, vreg_types: &BTreeMap<VReg, Type>) -> u32 {
    vreg_types
        .get(&vreg)
        .and_then(|ty| ty.byte_size())
        .unwrap_or(slots::CELL_BYTES as usize)
        .max(slots::CELL_BYTES as usize) as u32
}

/// Give `mint` whatever type `like` has, so a value that is spilled twice is
/// stored at the same width both times.
///
/// An assignment rather than an insertion, `like` having no type included. The
/// allocator discards a whole colouring attempt and retries with fewer merges,
/// and the retry mints the same VReg indices for different values -- an entry
/// left behind by the attempt before would otherwise decide the second one's
/// slot width.
pub fn carry_vreg_type(vreg_types: &mut BTreeMap<VReg, Type>, like: VReg, mint: VReg) {
    match vreg_types.get(&like).cloned() {
        Some(ty) => vreg_types.insert(mint, ty),
        None => vreg_types.remove(&mint),
    };
}

/// One more than the highest VReg `schedules` name.
pub fn first_unused_vreg(schedules: &[Vec<ScheduledInst>]) -> u32 {
    let insts = schedules.iter().flatten();
    let vregs = insts.flat_map(|inst| inst.operands.iter().chain([&inst.dst]));
    vregs.map(|v| v.0 + 1).max().unwrap_or(0)
}

/// Build a function-wide VReg class map by scanning all blocks' schedules.
///
/// Iterates over every block's scheduled instructions and merges the per-block
/// class maps into a single `BTreeMap<VReg, RegClass>`. This is the source of
/// truth for `reg_class` when building a function-wide `InterferenceGraph`, so
/// cross-block live-in VRegs whose def is in another block get the correct class
/// from the start rather than defaulting to GPR.
pub fn build_vreg_classes_from_all_blocks(
    block_schedules: &[Vec<ScheduledInst>],
) -> BTreeMap<VReg, RegClass> {
    let mut map: BTreeMap<VReg, RegClass> = BTreeMap::new();
    for sched in block_schedules {
        for (&vreg, &class) in &build_vreg_classes_from_insts(sched) {
            // A block that saw the definition wins over one that saw only a use
            // and fell back to the GPR default: XMM and Flags are both stated by
            // a defining op, GPR is also what "no idea" looks like.
            let entry = map.entry(vreg).or_insert(class);
            if class != RegClass::GPR {
                *entry = class;
            }
        }
    }
    map
}

/// Returns the class of every VReg `insts` name, `GPR` for one used here with
/// nothing to say otherwise.
pub fn build_vreg_classes_from_insts(insts: &[ScheduledInst]) -> BTreeMap<VReg, RegClass> {
    let mut map: BTreeMap<VReg, RegClass> = BTreeMap::new();
    for inst in insts {
        map.insert(inst.dst, inst.op.result_reg_class());
        for &op in &inst.operands {
            map.entry(op).or_insert(RegClass::GPR);
        }
    }
    // A value defined in another block is classed by what reads it here.
    for inst in insts {
        if inst.op.operand_reg_class() == Some(RegClass::XMM) {
            for &op in &inst.operands {
                map.insert(op, RegClass::XMM);
            }
        }
    }
    // Flags last, so it wins over the GPR default an earlier pass gave a value
    // it saw as an operand before reaching its definition.
    //
    // Two shapes produce one: an op whose result *is* the flags, and `Proj1` of
    // a pair whose second element is flags -- which is every pair-producing op
    // except a division, whose `Proj1` is the remainder and a real register
    // value. That distinction cannot be made from the projection alone, so it
    // is made from the op defining its operand, the same way `lower` makes
    // it.
    let def_op: BTreeMap<VReg, &Op> = insts.iter().map(|i| (i.dst, &i.op)).collect();
    for inst in insts {
        if inst.op.produces_flags() {
            map.insert(inst.dst, RegClass::Flags);
            continue;
        }
        if matches!(inst.op, Op::Pure(PureOp::Proj1))
            && let Some(&src) = inst.operands.first()
            // A projection whose pair is defined in another block is not a
            // flags projection: flags cannot cross a block boundary, and
            // linearization re-emits them per block for that reason.
            && let Some(src_op) = def_op.get(&src)
            && !src_op.result_in_fixed_regs()
        {
            map.insert(inst.dst, RegClass::Flags);
        }
    }
    map
}
