use crate::schedule::scheduler::ScheduledInst;

use super::interference::VRegSet;

/// The live sets are sorted `Vec`s rather than `BTreeSet`s because the backward
/// pass materializes one per program point by copying the running set: a block
/// of `n` instructions with `L` values live pays `n` copies. As a tree that is
/// `n * L` heap nodes; as a sorted `Vec` it is `n` allocations of `4L` bytes.
/// The order is ascending either way, so every caller that walks a live set sees
/// what it saw before.
pub struct LivenessInfo {
    /// For each program point (instruction index), the set of live VRegs.
    /// `live_at[i]` is the set live *before* instruction `i` executes.
    pub live_at: Vec<VRegSet>,
    /// Live-in set for the block (live before the first instruction).
    pub live_in: VRegSet,
    /// Live-out set for the block (live after the last instruction).
    pub live_out: VRegSet,
}

impl LivenessInfo {
    /// The VRegs live after instruction `i`.
    pub fn live_after(&self, i: usize) -> &VRegSet {
        self.live_at.get(i + 1).unwrap_or(&self.live_out)
    }
}

/// Compute liveness for a single basic block's scheduled instructions.
///
/// `block_live_out` is the set of VRegs live out of this block (used by
/// successors / block params).
///
/// Backward pass:
///   live = block_live_out
///   For each inst in reverse:
///     `live_at[i]` = live after removing dst, then adding uses
///     Remove dst from live (if this inst defines it)
///     Add all operands to live
///   live_in = live after processing all instructions
pub fn compute_liveness(insts: &[ScheduledInst], block_live_out: &VRegSet) -> LivenessInfo {
    compute_liveness_excluding(insts, block_live_out, &VRegSet::new())
}

/// Liveness where `slot_resident` VRegs are not uses.
///
/// A slot-resident VReg is one the allocator decided lives in a frame slot for
/// its whole range: a call argument that goes on the stack, which
/// `abi::setup_call_args` pushes straight out of memory. It appears in the call
/// barrier's operand list because that list is positional and the lowering reads
/// argument `i` from operand `i`, but it is not read out of a register anywhere,
/// so counting it as live claims a register that nothing needs. It has no
/// definition either, so counting it would carry it back to the function's entry.
pub fn compute_liveness_excluding(
    insts: &[ScheduledInst],
    block_live_out: &VRegSet,
    slot_resident: &VRegSet,
) -> LivenessInfo {
    let n = insts.len();
    let mut live_at: Vec<VRegSet> = vec![VRegSet::new(); n];
    let mut live: VRegSet = block_live_out.clone();

    for i in (0..n).rev() {
        let inst = &insts[i];

        // Remove the definition: if this VReg is defined here, it's not live
        // before this instruction (in SSA form, each VReg is defined once).
        live.remove(inst.dst.0 as usize);

        // Add uses: VRegs used by this instruction are live before it.
        for &op in &inst.operands {
            if slot_resident.contains(op.0 as usize) {
                continue;
            }
            live.insert(op.0 as usize);
        }

        // live_at[i] = set of VRegs live before instruction i.
        live_at[i] = live.clone();
    }

    let live_in = live;

    LivenessInfo {
        live_at,
        live_in,
        live_out: block_live_out.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::extract::VReg;
    use crate::ir::effectful::Line;
    use crate::ir::op::{MachOp, Op, PureOp};
    use crate::ir::types::Type;

    fn iconst_inst(dst: u32) -> ScheduledInst {
        ScheduledInst {
            op: Op::Pure(PureOp::Iconst(dst as i64, Type::I64)),
            dst: VReg(dst),
            operands: vec![],
            line: Line::NONE,
        }
    }

    fn add_inst(dst: u32, a: u32, b: u32) -> ScheduledInst {
        ScheduledInst {
            op: Op::Mach(MachOp::X86Add),
            dst: VReg(dst),
            operands: vec![VReg(a), VReg(b)],
            line: Line::NONE,
        }
    }

    fn use_inst(dst: u32, src: u32) -> ScheduledInst {
        ScheduledInst {
            op: Op::Pure(PureOp::Proj0),
            dst: VReg(dst),
            operands: vec![VReg(src)],
            line: Line::NONE,
        }
    }

    // Straight-line: VReg live from def to last use.
    //
    // v0 = iconst  (inst 0)
    // v1 = iconst  (inst 1)
    // v2 = add(v0, v1)  (inst 2)
    // v3 = use(v2)  (inst 3)
    //
    // v0 is live at instructions 0 (as result), 2 (as operand).
    // After backward pass: live_at[i] = live *before* inst i.
    // live_at[2] must contain v0 and v1 (used there).
    // live_at[0] must NOT contain v0 (it's defined there, not live before).
    #[test]
    fn straight_line_liveness() {
        let insts = vec![
            iconst_inst(0),    // v0 = iconst
            iconst_inst(1),    // v1 = iconst
            add_inst(2, 0, 1), // v2 = add(v0, v1)
            use_inst(3, 2),    // v3 = use(v2)
        ];
        let live_out = VRegSet::new();
        let info = compute_liveness(&insts, &live_out);

        // Before inst 2 (add): v0 and v1 must be live.
        assert!(info.live_at[2].contains(0), "v0 live before inst 2");
        assert!(info.live_at[2].contains(1), "v1 live before inst 2");

        // Before inst 3 (use): v2 must be live.
        assert!(info.live_at[3].contains(2), "v2 live before inst 3");

        // v0 is not live before inst 0 (it's defined there).
        assert!(!info.live_at[0].contains(0), "v0 not live before its def");

        // live_in: nothing is live before the block (all defs are inside).
        assert!(
            info.live_in.is_empty(),
            "no VRegs live in for this block: {:?}",
            info.live_in
        );
    }

    // Cross-block: VReg in live_out propagated correctly.
    //
    // If v0 is in live_out (used by a successor), it should be live throughout.
    #[test]
    fn cross_block_live_out() {
        let insts = vec![
            iconst_inst(0), // v0 = iconst
            iconst_inst(1), // v1 = iconst
        ];
        let mut live_out = VRegSet::new();
        live_out.insert(0); // v0 is used in a successor block

        let info = compute_liveness(&insts, &live_out);

        // v0 should be in live_out.
        assert!(info.live_out.contains(0));

        // v0 is defined at inst 0, so before inst 0 it's not live.
        // But after inst 0 it should be live (since it's in live_out).
        // live_at[1] = live before inst 1: v0 should be here since live_out includes it
        // and nothing kills it after inst 0.
        assert!(
            info.live_at[1].contains(0),
            "v0 should be live at inst 1 since it's in live_out"
        );
    }

    // Block parameter liveness.
    //
    // A VReg that appears only in live_out (used as a block param) should be
    // live_in if it's defined outside this block.
    #[test]
    fn block_param_liveness() {
        // The block uses v5 which is defined outside (in a predecessor).
        // Inst: v6 = use(v5)
        let insts = vec![use_inst(6, 5)];
        let live_out = VRegSet::new();

        let info = compute_liveness(&insts, &live_out);

        // v5 is used in inst 0, so it must be live_in.
        assert!(
            info.live_in.contains(5),
            "v5 (external param) must be in live_in"
        );

        // live_at[0] must contain v5.
        assert!(info.live_at[0].contains(5), "v5 must be live before inst 0");
    }
}
