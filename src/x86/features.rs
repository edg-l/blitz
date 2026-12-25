//! Which instructions past the x86-64 baseline the processor has.

/// The instruction sets the code may use besides the baseline, which has SSE2 and none of
/// these. Code that uses one faults, or computes something else, on a processor without it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    pub popcnt: bool,
    /// A processor without it runs `lzcnt` as `bsr`, which gives another number.
    pub lzcnt: bool,
    /// `andn`, `blsr`, `blsi` and `blsmsk`.
    pub bmi1: bool,
    /// `shlx`, `shrx`, `sarx` and `rorx`.
    pub bmi2: bool,
    /// `pmulld`, and the minimum and maximum of every integer lane up to 32 bits.
    pub sse41: bool,
    /// Integer vectors of 32 bytes, with an operating system that keeps their registers.
    pub avx2: bool,
}

impl CpuFeatures {
    /// What every x86-64 processor has.
    pub const BASELINE: Self = Self {
        popcnt: false,
        lzcnt: false,
        bmi1: false,
        bmi2: false,
        sse41: false,
        avx2: false,
    };
    /// Level x86-64-v2 of the System V ABI (3.1.1).
    pub const V2: Self = Self {
        popcnt: true,
        sse41: true,
        ..Self::BASELINE
    };
    /// Level x86-64-v3 of the System V ABI (3.1.1).
    pub const V3: Self = Self {
        popcnt: true,
        lzcnt: true,
        bmi1: true,
        bmi2: true,
        sse41: true,
        avx2: true,
    };

    /// What the processor this runs on has.
    #[cfg(target_arch = "x86_64")]
    pub fn native() -> Self {
        Self {
            popcnt: is_x86_feature_detected!("popcnt"),
            lzcnt: is_x86_feature_detected!("lzcnt"),
            bmi1: is_x86_feature_detected!("bmi1"),
            bmi2: is_x86_feature_detected!("bmi2"),
            sse41: is_x86_feature_detected!("sse4.1"),
            avx2: is_x86_feature_detected!("avx2"),
        }
    }

    /// The set `-march=name` stands for in gcc and clang, or `None` for one not known here.
    pub fn of_level(name: &str) -> Option<Self> {
        Some(match name {
            "x86-64" => Self::BASELINE,
            "x86-64-v2" => Self::V2,
            "x86-64-v3" => Self::V3,
            #[cfg(target_arch = "x86_64")]
            "native" => Self::native(),
            _ => return None,
        })
    }

    /// The switch `-mname` stands for in gcc and clang.
    pub fn switch(&mut self, name: &str) -> Option<&mut bool> {
        Some(match name {
            "popcnt" => &mut self.popcnt,
            "lzcnt" => &mut self.lzcnt,
            "bmi" => &mut self.bmi1,
            "bmi2" => &mut self.bmi2,
            "sse4.1" => &mut self.sse41,
            "avx2" => &mut self.avx2,
            _ => return None,
        })
    }
}
