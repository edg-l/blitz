/// x86-64 register class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RegClass {
    GPR,
    XMM,
    /// EFLAGS, of which the machine has exactly one.
    ///
    /// A comparison's result is a value like any other -- it is defined, it is
    /// live to its use, two of them live at once would conflict -- but it lives
    /// in a register no instruction names and no move can copy. Left in the GPR
    /// class it takes a general register it never occupies and an interference
    /// edge to everything live at its definition, which is chromatic number
    /// spent on nothing: 35 of 196 values in one measured function.
    Flags,
}

/// Physical x86-64 registers (GPR and XMM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Reg {
    RAX = 0,
    RCX = 1,
    RDX = 2,
    RBX = 3,
    RSP = 4,
    RBP = 5,
    RSI = 6,
    RDI = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
    XMM0 = 16,
    XMM1 = 17,
    XMM2 = 18,
    XMM3 = 19,
    XMM4 = 20,
    XMM5 = 21,
    XMM6 = 22,
    XMM7 = 23,
    XMM8 = 24,
    XMM9 = 25,
    XMM10 = 26,
    XMM11 = 27,
    XMM12 = 28,
    XMM13 = 29,
    XMM14 = 30,
    XMM15 = 31,
}

impl Reg {
    /// Hardware encoding: low 4 bits of the register number used in REX/ModRM/SIB.
    /// GPRs: RAX=0..R15=15. XMMs: XMM0=0..XMM15=15.
    pub fn hw_enc(self) -> u8 {
        (self as u8) & 0xF
    }

    /// True for R8-R15 and XMM8-XMM15 (require REX.R/B/X extension bit).
    pub fn needs_rex_ext(self) -> bool {
        let v = self as u8;
        // GPRs 8-15 and XMMs 24-31 (i.e. XMM8-XMM15)
        (8..=15).contains(&v) || (24..=31).contains(&v)
    }

    /// XMM register `number`, if there is one.
    pub fn xmm(number: u8) -> Option<Self> {
        ALL_REGS.get(16 + usize::from(number)).copied()
    }

    pub fn is_gpr(self) -> bool {
        (self as u8) <= 15
    }

    pub fn is_xmm(self) -> bool {
        (self as u8) >= 16
    }

    pub fn reg_class(self) -> RegClass {
        if self.is_gpr() {
            RegClass::GPR
        } else {
            RegClass::XMM
        }
    }
}

pub(crate) const ALL_REGS: [Reg; 32] = {
    use Reg::*;
    [
        RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15, XMM0, XMM1,
        XMM2, XMM3, XMM4, XMM5, XMM6, XMM7, XMM8, XMM9, XMM10, XMM11, XMM12, XMM13, XMM14, XMM15,
    ]
};

/// A set of registers, one bit each.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct RegSet(u32);

impl RegSet {
    pub(crate) const EMPTY: Self = Self(0);
    pub(crate) const ALL: Self = Self(u32::MAX);

    pub(crate) const fn of(regs: &[Reg]) -> Self {
        let mut bits = 0;
        let mut i = 0;
        while i < regs.len() {
            bits |= 1 << regs[i] as u8;
            i += 1;
        }
        Self(bits)
    }

    pub fn iter(self) -> impl Iterator<Item = Reg> {
        ALL_REGS.into_iter().filter(move |&reg| self.contains(reg))
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    pub(crate) fn of_class(self, class: RegClass) -> Self {
        const GPRS: u32 = 0xffff;
        match class {
            RegClass::GPR => Self(self.0 & GPRS),
            RegClass::XMM => Self(self.0 & !GPRS),
            RegClass::Flags => Self::EMPTY,
        }
    }

    pub fn contains(self, reg: Reg) -> bool {
        self.0 & (1 << reg as u8) != 0
    }

    pub(crate) fn remove(&mut self, reg: Reg) {
        self.0 &= !(1 << reg as u8);
    }

    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub(crate) const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl std::fmt::Debug for RegSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl Extend<Reg> for RegSet {
    fn extend<I: IntoIterator<Item = Reg>>(&mut self, regs: I) {
        for reg in regs {
            self.0 |= 1 << reg as u8;
        }
    }
}

impl FromIterator<Reg> for RegSet {
    fn from_iter<I: IntoIterator<Item = Reg>>(regs: I) -> Self {
        let mut set = Self::default();
        set.extend(regs);
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reg_set_holds_the_first_and_the_last_register() {
        let mut set: RegSet = [Reg::RAX, Reg::XMM15].into_iter().collect();
        assert!(set.contains(Reg::RAX) && set.contains(Reg::XMM15));
        assert!(!set.contains(Reg::RCX) && !set.contains(Reg::XMM14));
        set.remove(Reg::XMM15);
        assert_eq!(set, [Reg::RAX].into_iter().collect());
        let both = set.union([Reg::RCX].into_iter().collect());
        assert_eq!(both.difference(set), [Reg::RCX].into_iter().collect());
    }

    #[test]
    fn gpr_hw_enc() {
        assert_eq!(Reg::RAX.hw_enc(), 0);
        assert_eq!(Reg::RCX.hw_enc(), 1);
        assert_eq!(Reg::RDX.hw_enc(), 2);
        assert_eq!(Reg::RBX.hw_enc(), 3);
        assert_eq!(Reg::RSP.hw_enc(), 4);
        assert_eq!(Reg::RBP.hw_enc(), 5);
        assert_eq!(Reg::RSI.hw_enc(), 6);
        assert_eq!(Reg::RDI.hw_enc(), 7);
        assert_eq!(Reg::R8.hw_enc(), 8);
        assert_eq!(Reg::R9.hw_enc(), 9);
        assert_eq!(Reg::R10.hw_enc(), 10);
        assert_eq!(Reg::R11.hw_enc(), 11);
        assert_eq!(Reg::R12.hw_enc(), 12);
        assert_eq!(Reg::R13.hw_enc(), 13);
        assert_eq!(Reg::R14.hw_enc(), 14);
        assert_eq!(Reg::R15.hw_enc(), 15);
    }

    #[test]
    fn xmm_hw_enc() {
        assert_eq!(Reg::XMM0.hw_enc(), 0);
        assert_eq!(Reg::XMM1.hw_enc(), 1);
        assert_eq!(Reg::XMM7.hw_enc(), 7);
        assert_eq!(Reg::XMM8.hw_enc(), 8);
        assert_eq!(Reg::XMM15.hw_enc(), 15);
    }

    #[test]
    fn needs_rex_ext() {
        // GPRs 0-7 do not need REX extension
        for r in [
            Reg::RAX,
            Reg::RCX,
            Reg::RDX,
            Reg::RBX,
            Reg::RSP,
            Reg::RBP,
            Reg::RSI,
            Reg::RDI,
        ] {
            assert!(!r.needs_rex_ext(), "{r:?} should not need REX ext");
        }
        // R8-R15 need REX extension
        for r in [
            Reg::R8,
            Reg::R9,
            Reg::R10,
            Reg::R11,
            Reg::R12,
            Reg::R13,
            Reg::R14,
            Reg::R15,
        ] {
            assert!(r.needs_rex_ext(), "{r:?} should need REX ext");
        }
        // XMM0-XMM7 do not need REX extension
        for r in [
            Reg::XMM0,
            Reg::XMM1,
            Reg::XMM2,
            Reg::XMM3,
            Reg::XMM4,
            Reg::XMM5,
            Reg::XMM6,
            Reg::XMM7,
        ] {
            assert!(!r.needs_rex_ext(), "{r:?} should not need REX ext");
        }
        // XMM8-XMM15 need REX extension
        for r in [
            Reg::XMM8,
            Reg::XMM9,
            Reg::XMM10,
            Reg::XMM11,
            Reg::XMM12,
            Reg::XMM13,
            Reg::XMM14,
            Reg::XMM15,
        ] {
            assert!(r.needs_rex_ext(), "{r:?} should need REX ext");
        }
    }

    #[test]
    fn reg_class() {
        assert_eq!(Reg::RAX.reg_class(), RegClass::GPR);
        assert_eq!(Reg::R15.reg_class(), RegClass::GPR);
        assert_eq!(Reg::XMM0.reg_class(), RegClass::XMM);
        assert_eq!(Reg::XMM15.reg_class(), RegClass::XMM);
    }
}
