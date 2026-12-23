//! A table of 16 entries that says a linear function of four bits.

use crate::ir::types::Type;

/// For each four-bit number, the xor of the columns its set bits choose.
///
/// Linear over GF(2): entry `a ^ b` is entry `a` xor entry `b`. So the four columns say
/// all of it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct XorTable {
    /// The type of an entry, an integer.
    pub ty: Type,
    columns: Box<[u64; 4]>,
}

impl XorTable {
    /// How many index bits a table covers.
    pub const BITS: u32 = 4;

    /// The table with these columns, which must fit `ty`.
    pub fn new(ty: Type, columns: [u64; 4]) -> Self {
        assert!(ty.is_integer(), "a table of {ty:?}");
        let fits = columns.iter().all(|c| c >> (ty.bit_width() - 1) <= 1);
        assert!(fits, "columns {columns:x?} are wider than {ty:?}");
        XorTable {
            ty,
            columns: Box::new(columns),
        }
    }

    /// Entry `index`, or `None` past the end.
    pub fn entry(&self, index: u64) -> Option<u64> {
        (index < 1 << Self::BITS).then(|| {
            let chosen = (0..4).filter(|bit| index >> bit & 1 == 1);
            chosen.fold(0, |sum, bit| sum ^ self.columns[bit])
        })
    }

    /// Every bit some entry has set.
    pub fn bits(&self) -> u64 {
        self.columns.iter().fold(0, |all, c| all | c)
    }

    /// The `.rodata` symbol of the table. Named by its contents, so every function that
    /// needs one table shares it.
    pub fn symbol(&self) -> String {
        let [a, b, c, d] = *self.columns;
        format!(".Lxor{}.{a:x}.{b:x}.{c:x}.{d:x}", self.ty.bit_width())
    }

    /// The entries as they lie in memory.
    pub fn bytes(&self) -> Vec<u8> {
        let width = self.ty.bit_width() as usize / 8;
        let entries = (0..1 << Self::BITS).filter_map(|i| self.entry(i));
        entries
            .flat_map(|e| e.to_le_bytes().into_iter().take(width))
            .collect()
    }
}
