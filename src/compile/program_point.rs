/// A stable, total-ordered program point within a function.
///
/// Points are lexicographically ordered: first by `block` index (in the
/// function-scope schedule), then by `inst` index within the block.
///
/// Special sentinel values:
/// - `BLOCK_ENTRY(b)`: `inst = 0` -- before any instruction in block `b`.
/// - `BLOCK_EXIT(b)`:  `inst = u32::MAX` -- after all instructions in block `b`.
///
/// Regular instruction points use `inst` values in `1..u32::MAX - 1` so they
/// sort after `BLOCK_ENTRY` and before `BLOCK_EXIT`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct ProgramPoint {
    pub block: u32,
    pub inst: u32,
}

impl ProgramPoint {
    /// The point immediately before any scheduled instruction in `block_idx`.
    pub fn block_entry(block_idx: usize) -> Self {
        ProgramPoint {
            block: block_idx as u32,
            inst: 0,
        }
    }

    /// The point immediately after all scheduled instructions in `block_idx`.
    pub fn block_exit(block_idx: usize) -> Self {
        ProgramPoint {
            block: block_idx as u32,
            inst: u32::MAX,
        }
    }

    /// The point for a regular instruction at `inst_idx` within `block_idx`.
    ///
    /// `inst_idx` must be in the range `1..u32::MAX - 1` (i.e. not 0 or
    /// `u32::MAX`), which is guaranteed as long as schedules remain under
    /// ~4 billion instructions.
    pub fn inst_point(block_idx: usize, inst_idx: usize) -> Self {
        debug_assert!(
            inst_idx > 0 && inst_idx < (u32::MAX - 1) as usize,
            "inst_idx {inst_idx} must be in 1..u32::MAX-1"
        );
        ProgramPoint {
            block: block_idx as u32,
            inst: inst_idx as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordering() {
        // Same block: smaller inst comes first.
        let p0 = ProgramPoint::block_entry(0);
        let p1 = ProgramPoint::inst_point(0, 1);
        let p2 = ProgramPoint::inst_point(0, 5);
        let px = ProgramPoint::block_exit(0);
        assert!(p0 < p1);
        assert!(p1 < p2);
        assert!(p2 < px);

        // Different blocks: block 0 < block 1 regardless of inst.
        let q0 = ProgramPoint::block_exit(0);
        let q1 = ProgramPoint::block_entry(1);
        assert!(q0 < q1);

        // Reflexivity.
        assert_eq!(p1, p1);
        assert!(p1 <= p1);
    }

    #[test]
    fn entry_exit_distinct() {
        let entry = ProgramPoint::block_entry(0);
        let exit = ProgramPoint::block_exit(0);
        assert_ne!(entry, exit);
        assert!(entry < exit);

        // Entry of block 1 comes after exit of block 0 in total order.
        let entry1 = ProgramPoint::block_entry(1);
        assert!(exit < entry1);

        // Different blocks have different entry/exit.
        assert_ne!(ProgramPoint::block_entry(0), ProgramPoint::block_entry(1));
        assert_ne!(ProgramPoint::block_exit(0), ProgramPoint::block_exit(1));
    }
}
