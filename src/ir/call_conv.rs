//! Which calling convention a function or a call follows, and how it passes one argument.

use crate::ir::types::Type;

/// How arguments, results and registers cross a call.
///
/// What each says about registers and the stack is in `x86::abi`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CallConv {
    /// System V AMD64 ABI, section 3.2: Linux.
    #[default]
    SysV,
    /// The x64 calling convention of Windows, which gcc and clang have as `ms_abi`.
    Win64,
    /// How the processor enters a handler for an interrupt or an exception (Intel SDM, volume
    /// 3A, section 6.14), as gcc's `interrupt` attribute has it. No call uses it.
    ///
    /// The function gives back every register and returns with `iretq`. Its first parameter, if
    /// it has any, is the address of what the processor pushed: RIP, CS, RFLAGS, RSP and SS,
    /// eight bytes each, which the function may change. Its second is the error code.
    Interrupt {
        /// Whether the processor pushes an error code for this vector, as for a page fault.
        error_code: bool,
    },
}

/// How a signature passes one argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArgType {
    /// A value, in a register while there are some left and on the stack after.
    Value(Type),
    /// A copy of this many bytes of memory, on the stack whatever registers are left. For a
    /// struct the ABI does not pass in registers (System V AMD64 ABI 3.2.3, class MEMORY).
    ///
    /// The caller gives the address of what is copied, and the parameter is the address of
    /// the copy, which is the callee's to change. A multiple of 8, aligned to 8.
    ///
    /// A copy of no bytes is the address of the stack arguments behind it. That is how a
    /// variadic function finds those it has no name for, with a parameter for each argument
    /// register that is left ahead of it to find the others.
    Copy { bytes: u32 },
}

impl ArgType {
    /// The type of the value that stands for the argument in the IR, an address for a copy.
    pub fn ty(&self) -> Type {
        match self {
            ArgType::Value(ty) => ty.clone(),
            ArgType::Copy { .. } => Type::I64,
        }
    }

    pub fn is_copy(&self) -> bool {
        matches!(self, ArgType::Copy { .. })
    }
}

impl From<Type> for ArgType {
    fn from(ty: Type) -> Self {
        ArgType::Value(ty)
    }
}
