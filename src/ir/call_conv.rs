//! Which calling convention a function or a call follows.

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
