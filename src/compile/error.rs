//! What a failed compilation reports, and the sink for per-phase statistics.

use crate::ir::effectful::BlockId;

#[derive(Debug)]
pub struct CompileError {
    pub phase: String,
    pub message: String,
    pub location: Option<IrLocation>,
}

impl CompileError {
    /// Returns an error about the function named `function` as a whole.
    pub(crate) fn new(phase: &str, function: &str, message: impl Into<String>) -> Self {
        CompileError {
            phase: phase.into(),
            message: message.into(),
            location: Some(IrLocation {
                function: function.into(),
                block: None,
                inst: None,
            }),
        }
    }

    /// Narrows the error to one block.
    pub(crate) fn in_block(mut self, block: BlockId) -> Self {
        if let Some(location) = &mut self.location {
            location.block = Some(block);
        }
        self
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "phase '{}': {}", self.phase, self.message)?;
        if let Some(loc) = &self.location {
            write!(f, " (in function '{}'", loc.function)?;
            if let Some(b) = loc.block {
                write!(f, ", block {b}")?;
            }
            write!(f, ")")?;
        }
        Ok(())
    }
}

impl std::error::Error for CompileError {}

#[derive(Debug)]
pub struct IrLocation {
    pub function: String,
    pub block: Option<u32>,
    pub inst: Option<usize>,
}

pub trait DiagnosticSink {
    fn phase_stats(&mut self, phase: &str, stats: &str);
}
