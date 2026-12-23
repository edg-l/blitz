//! Machine code that a function runs as one of its operations.

use std::sync::Arc;

use crate::x86::abi::SCRATCH_GPR;
use crate::x86::encode::Reloc;
use crate::x86::reg::{Reg, RegSet};

/// Code from outside the compiler, such as an `asm` statement of C, and the registers it
/// works in.
///
/// It leaves RSP and RBP as it found them. It may read and write any memory and the flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineCode {
    pub code: Vec<u8>,
    /// Where symbols go in `code`, counted from its start.
    pub relocations: Vec<Reloc>,
    /// The register it reads each operand in. It may overwrite them.
    pub inputs: Vec<Reg>,
    /// The register it leaves its result in, which can be one of `inputs`.
    pub output: Option<Reg>,
    /// Every other register it overwrites.
    pub clobbers: Vec<Reg>,
    /// Whether it pushes, calls or moves RSP in any other way. It then starts with RSP
    /// aligned to 16 bytes and nothing of the function's below it, and the function has a
    /// frame pointer, by which debuggers find their way out of the middle of it.
    pub uses_stack: bool,
}

impl MachineCode {
    /// Every register that may hold something else once it has run.
    pub fn overwritten(&self) -> RegSet {
        let named = self.inputs.iter().chain(&self.output).chain(&self.clobbers);
        named.copied().collect()
    }

    /// Why no function could run it, if none could.
    pub(crate) fn defect(&self) -> Option<String> {
        let operands = || self.inputs.iter().chain(&self.output);
        if let Some(reg) = operands().find(|r| !r.is_gpr() || **r == SCRATCH_GPR) {
            return Some(format!("an operand of machine code cannot be in {reg:?}"));
        }
        let distinct: RegSet = self.inputs.iter().copied().collect();
        if distinct.len() != self.inputs.len() {
            return Some(format!("two inputs share a register: {:?}", self.inputs));
        }
        [Reg::RSP, Reg::RBP]
            .into_iter()
            .find(|&reg| self.overwritten().contains(reg))
            .map(|reg| format!("machine code cannot take {reg:?}, which holds the frame"))
    }
}

/// What the passes know of a [`MachineCode`] that a function runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AsmOp {
    /// Its place in `Function::machine_code`.
    pub code: u32,
    pub inputs: u8,
    pub has_output: bool,
    pub uses_stack: bool,
    /// The registers it takes from the allocator.
    pub overwritten: RegSet,
}

impl AsmOp {
    pub(crate) fn new(index: usize, code: &Arc<MachineCode>) -> Self {
        let mut overwritten = code.overwritten();
        // No value is ever in it.
        overwritten.remove(SCRATCH_GPR);
        Self {
            code: index as u32,
            inputs: code.inputs.len() as u8,
            has_output: code.output.is_some(),
            uses_stack: code.uses_stack,
            overwritten,
        }
    }
}
