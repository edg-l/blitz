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
}
