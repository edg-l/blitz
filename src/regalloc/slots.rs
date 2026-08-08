//! Frame spill slots: one numbering for the whole function, with an owner.
//!
//! Three passes spill, at three different points in the pipeline: the
//! early-barrier live-range shortening in `compile::barrier`, the
//! pressure-driven splitter, and the register allocator's own spill loop. All
//! three write slot indices into `Op::SpillStore` / `Op::SpillLoad` in the same
//! instruction stream, and a slot index is a frame displacement in disguise --
//! `spill_offset + slot * 8`. Two passes choosing one index puts two values in
//! one 8-byte cell.
//!
//! So every slot comes from one allocator per function, which makes the indices
//! distinct by construction. The owner recorded beside each slot is what the
//! index cannot say on its own: which pass a slot belongs to is recoverable
//! from a number range only while the pass order and each pass's slot count
//! hold, and nothing enforces either.
//!
//! The owner lives here rather than in the op, because an op names a frame
//! address and two ops naming the same address must stay equal. This table is
//! the single answer to "who owns slot n".
//!
//! It answers how *wide* slot n is for the same reason. A `V128` is sixteen
//! bytes and a cell is eight, so one takes two consecutive indices -- and the
//! store that fills it, the load that empties it and the phi copy that moves it
//! between two of them all have to agree on that, or half the value travels.
//! Recording the width against the slot rather than on each op is what makes
//! them agree by construction: there is one width per frame address, stated
//! where the address is minted.

/// The pass a spill slot belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotOwner {
    /// `compile::barrier::insert_early_barrier_spills`, which shortens a barrier
    /// result's live range when its consumer is two or more barrier groups away.
    EarlyBarrier,
    /// The pressure-driven splitter's cross-block spills and block-param slot
    /// routing.
    Splitter,
    /// The register allocator's own spill loop.
    Allocator,
}

impl SlotOwner {
    pub fn as_str(self) -> &'static str {
        match self {
            SlotOwner::EarlyBarrier => "early-barrier",
            SlotOwner::Splitter => "splitter",
            SlotOwner::Allocator => "allocator",
        }
    }
}

/// One eight-byte cell of the frame's spill area.
#[derive(Clone, Copy, Debug)]
struct Cell {
    owner: SlotOwner,
    /// Bytes the value stored at this index occupies, or `0` for a cell that
    /// continues the slot before it.
    bytes: u32,
}

/// One frame cell in bytes, which is the width of a slot index.
pub const CELL_BYTES: u32 = 8;

/// Every spill slot of one function, in allocation order.
#[derive(Clone, Debug, Default)]
pub struct SlotAllocator {
    cells: Vec<Cell>,
}

impl SlotAllocator {
    pub fn new() -> Self {
        Self { cells: Vec::new() }
    }

    /// An eight-byte slot index no other pass holds, recorded against `owner`.
    pub fn alloc(&mut self, owner: SlotOwner) -> u32 {
        self.alloc_bytes(owner, CELL_BYTES)
    }

    /// A slot wide enough for `bytes`, as consecutive cells.
    ///
    /// Consecutive indices are contiguous frame bytes -- slot `n` is at
    /// `spill_offset + n * 8` -- so a sixteen-byte value is one slot whose index
    /// is the first of two, and the second belongs to it rather than being free.
    pub fn alloc_bytes(&mut self, owner: SlotOwner, bytes: u32) -> u32 {
        // Rounded up to a whole number of cells, so the width recorded here is
        // one a single move can have: a spilled `I32` is stored and reloaded as
        // eight bytes on purpose, since the cell is eight bytes wide and the
        // upper half is nobody else's.
        let width = bytes.max(CELL_BYTES).next_multiple_of(CELL_BYTES);
        let slot = self.cells.len() as u32;
        self.cells.push(Cell {
            owner,
            bytes: width,
        });
        for _ in 1..width / CELL_BYTES {
            self.cells.push(Cell { owner, bytes: 0 });
        }
        slot
    }

    /// How many 8-byte cells the frame must reserve.
    pub fn count(&self) -> u32 {
        self.cells.len() as u32
    }

    /// How many bytes the value in `slot` occupies, or `None` for an index no
    /// pass minted and for one that continues the slot before it.
    ///
    /// This is what the move at either end of a slot is sized from: eight bytes
    /// go through `movsd`, sixteen through `movdqu`, and reading the answer off
    /// the slot rather than off the value is what keeps a store and its reload
    /// the same width when the value's own type is out of reach.
    pub fn bytes(&self, slot: u32) -> Option<u32> {
        self.cells
            .get(slot as usize)
            .map(|c| c.bytes)
            .filter(|&b| b != 0)
    }

    /// The pass that allocated `slot`, or `None` for an index no pass minted --
    /// which is a slot reference the frame does not cover.
    pub fn owner(&self, slot: u32) -> Option<SlotOwner> {
        self.cells.get(slot as usize).map(|c| c.owner)
    }

    /// How many cells `owner` holds, for tracing.
    pub fn cells_owned_by(&self, owner: SlotOwner) -> usize {
        self.cells.iter().filter(|c| c.owner == owner).count()
    }

    /// Give back every slot allocated since the count was `mark`.
    ///
    /// For a pass that allocates while *attempting* something and then discards
    /// the attempt. The allocator's optimistic coalescing is the one that does:
    /// an attempt that fails to colour is thrown away whole and retried with
    /// fewer merges, and its slots would otherwise stay reserved in the frame
    /// with nothing referring to them.
    ///
    /// Sound only because the discarded attempt's instructions go with it.
    /// Truncating while a live `SpillStore` still names one of these indices
    /// would hand the same cell to the next pass.
    pub fn rollback_to(&mut self, mark: u32) {
        debug_assert!(
            mark <= self.count(),
            "rollback to {mark} past the current count {}",
            self.count(),
        );
        self.cells.truncate(mark as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_of_different_passes_never_share_an_index() {
        let mut slots = SlotAllocator::new();
        let a = slots.alloc(SlotOwner::EarlyBarrier);
        let b = slots.alloc(SlotOwner::Splitter);
        let c = slots.alloc(SlotOwner::EarlyBarrier);
        let d = slots.alloc(SlotOwner::Allocator);
        assert_eq!([a, b, c, d], [0, 1, 2, 3]);
        assert_eq!(slots.count(), 4);
    }

    #[test]
    fn each_slot_remembers_its_owner() {
        let mut slots = SlotAllocator::new();
        let early = slots.alloc(SlotOwner::EarlyBarrier);
        let split = slots.alloc(SlotOwner::Splitter);
        let alloc = slots.alloc(SlotOwner::Allocator);
        assert_eq!(slots.owner(early), Some(SlotOwner::EarlyBarrier));
        assert_eq!(slots.owner(split), Some(SlotOwner::Splitter));
        assert_eq!(slots.owner(alloc), Some(SlotOwner::Allocator));
    }

    #[test]
    fn an_unallocated_index_has_no_owner() {
        let mut slots = SlotAllocator::new();
        slots.alloc(SlotOwner::Splitter);
        assert_eq!(slots.owner(1), None);
    }

    #[test]
    fn a_sixteen_byte_slot_takes_the_index_after_it_too() {
        let mut slots = SlotAllocator::new();
        let wide = slots.alloc_bytes(SlotOwner::Splitter, 16);
        let next = slots.alloc(SlotOwner::Allocator);
        assert_eq!([wide, next], [0, 2]);
        assert_eq!(slots.count(), 3);
        assert_eq!(slots.bytes(wide), Some(16));
        // The continuation cell belongs to the wide slot: it is reserved in the
        // frame and named by nothing.
        assert_eq!(slots.owner(1), Some(SlotOwner::Splitter));
        assert_eq!(slots.bytes(1), None);
        assert_eq!(slots.bytes(next), Some(8));
    }

    #[test]
    fn a_narrow_type_still_occupies_a_whole_cell() {
        let mut slots = SlotAllocator::new();
        let a = slots.alloc_bytes(SlotOwner::Allocator, 4);
        let b = slots.alloc(SlotOwner::Allocator);
        assert_eq!([a, b], [0, 1]);
        assert_eq!(slots.bytes(a), Some(CELL_BYTES));
    }
}
