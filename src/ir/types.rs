use crate::x86::reg::RegClass;

/// IR type system for the Blitz compiler backend.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Type {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Flags,
    /// 128 bits in an XMM register, read and written whole.
    ///
    /// The element type is not part of it: every operation that cares carries
    /// its own lane width (`movdqu` moves bytes and `paddd` adds dwords, and
    /// the register holds the same bits either way), so a single vector type is
    /// what x86-64's SSE registers actually are. Loads and stores of it are
    /// unaligned by default -- `movdqu` costs nothing extra on any core this
    /// backend targets, and a 16-byte-aligned stack array is not something a C
    /// frontend can promise.
    V128,
    /// Two [`Type::V128`] side by side in a YMM register, which takes AVX2. Its instructions
    /// do to each half what those of a `V128` do.
    V256,
    Pair(Box<Type>, Box<Type>),
}

impl Type {
    /// Returns the bit width of this type. Panics on `Flags` and `Pair`.
    pub fn bit_width(&self) -> u32 {
        match self {
            Type::I8 => 8,
            Type::I16 => 16,
            Type::I32 => 32,
            Type::I64 => 64,
            Type::F32 => 32,
            Type::F64 => 64,
            Type::V128 => 128,
            Type::V256 => 256,
            Type::Flags => panic!("bit_width() called on Flags type"),
            Type::Pair(_, _) => panic!("bit_width() called on Pair type"),
        }
    }

    pub fn is_integer(&self) -> bool {
        matches!(self, Type::I8 | Type::I16 | Type::I32 | Type::I64)
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Type::F32 | Type::F64)
    }

    /// Which register file a value of this type lives in.
    ///
    /// **This is the question the allocator, the splitter and the ABI ask**, and
    /// it is not `is_float`: a vector is not a float and lives in the same
    /// registers.
    ///
    /// `Flags` answers `GPR` because EFLAGS is in neither file and the callers
    /// that reach it with one are counting pressure, where a flags value takes
    /// no register at all; `Pair` answers for its first element, which is the
    /// value half of every pair this backend builds.
    pub fn reg_class(&self) -> RegClass {
        match self {
            Type::F32 | Type::F64 | Type::V128 | Type::V256 => RegClass::XMM,
            Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::Flags => RegClass::GPR,
            Type::Pair(first, _) => first.reg_class(),
        }
    }

    /// Byte size of the type, or `None` for `Flags` and `Pair`.
    ///
    /// The natural size a frontend lays a field out with; see
    /// [`Self::align_bytes`] for the matching alignment and
    /// [`crate::ir::layout::Layout`] for putting the two together.
    pub fn byte_size(&self) -> Option<usize> {
        match self {
            Type::I8 => Some(1),
            Type::I16 => Some(2),
            Type::I32 => Some(4),
            Type::I64 => Some(8),
            Type::F32 => Some(4),
            Type::F64 => Some(8),
            Type::V128 => Some(16),
            Type::V256 => Some(32),
            Type::Flags | Type::Pair(_, _) => None,
        }
    }

    /// Natural alignment in bytes, or `None` for `Flags` and `Pair`.
    ///
    /// Every scalar this backend has is naturally aligned to its own size on
    /// x86-64, so this equals [`Self::byte_size`]. It exists separately because
    /// a layout is written in terms of both, and a frontend that says
    /// `align_bytes` where it means alignment keeps saying what it means if that
    /// ever stops being true.
    pub fn align_bytes(&self) -> Option<usize> {
        self.byte_size()
    }
}
