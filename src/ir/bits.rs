//! The bit instructions past the x86-64 baseline, each one a [`BitInst`].

use crate::x86::features::CpuFeatures;

/// An instruction on integers of 32 or 64 bits that writes a register of its own and leaves
/// its operands alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BitInst {
    /// How many bits are set.
    Popcnt,
    /// How many zeros are above the highest bit that is set.
    Lzcnt,
    /// `!a & b`
    Andn,
    /// `a & (a - 1)`: without the lowest bit that is set.
    Blsr,
    /// `a & -a`: only the lowest bit that is set.
    Blsi,
    /// `a ^ (a - 1)`: up to the lowest bit that is set.
    Blsmsk,
    /// `a << b`, with `b` modulo the width.
    Shlx,
    /// `a >> b` of an unsigned `a`, with `b` modulo the width.
    Shrx,
    /// `a >> b` of a signed `a`, with `b` modulo the width.
    Sarx,
}

impl BitInst {
    /// How many operands it reads.
    pub fn arity(self) -> usize {
        match self {
            Self::Popcnt | Self::Lzcnt | Self::Blsr | Self::Blsi | Self::Blsmsk => 1,
            Self::Andn | Self::Shlx | Self::Shrx | Self::Sarx => 2,
        }
    }

    /// Whether the second operand is an amount to shift by, whose type may be another.
    pub fn is_shift(self) -> bool {
        matches!(self, Self::Shlx | Self::Shrx | Self::Sarx)
    }

    /// Whether it writes EFLAGS. What it leaves there is not modelled.
    pub fn writes_flags(self) -> bool {
        !self.is_shift()
    }

    /// Whether a processor with `features` has it.
    pub fn is_in(self, features: CpuFeatures) -> bool {
        match self {
            Self::Popcnt => features.popcnt,
            Self::Lzcnt => features.lzcnt,
            Self::Andn | Self::Blsr | Self::Blsi | Self::Blsmsk => features.bmi1,
            Self::Shlx | Self::Shrx | Self::Sarx => features.bmi2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Popcnt => "popcnt",
            Self::Lzcnt => "lzcnt",
            Self::Andn => "andn",
            Self::Blsr => "blsr",
            Self::Blsi => "blsi",
            Self::Blsmsk => "blsmsk",
            Self::Shlx => "shlx",
            Self::Shrx => "shrx",
            Self::Sarx => "sarx",
        }
    }

    /// What it computes of operands of `width` bits, whose upper bits are clear. `b` is 0 for
    /// an instruction of one operand.
    pub fn eval(self, a: u64, b: u64, width: u32) -> u64 {
        let all = u64::MAX >> (64 - width);
        let by = b as u32 % width;
        let result = match self {
            Self::Popcnt => u64::from(a.count_ones()),
            Self::Lzcnt => u64::from(a.leading_zeros() - (64 - width)),
            Self::Andn => !a & b,
            Self::Blsr => a & a.wrapping_sub(1),
            Self::Blsi => a & a.wrapping_neg(),
            Self::Blsmsk => a ^ a.wrapping_sub(1),
            Self::Shlx => a << by,
            Self::Shrx => a >> by,
            Self::Sarx => {
                let unused = 64 - width;
                (((a << unused) as i64 >> unused) >> by) as u64
            }
        };
        result & all
    }
}
