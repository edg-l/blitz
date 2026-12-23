use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::effectful::Line;
use crate::ir::op::{Op, PseudoOp};
use crate::ir::types::Type;
use crate::schedule::scheduler::ScheduledInst;

use super::slots::{SlotAllocator, SlotOwner};
use super::{carry_vreg_type, class_of, slot_bytes};

pub(crate) const LOOP_DEPTH_PENALTY_BASE: u64 = 10;

// ── Spill/reload pseudo-op markers ───────────────────────────────────────────
//
// Spills and reloads are encoded as dedicated Op variants:
//   Op::Pseudo(PseudoOp::SpillStore(slot))    - GPR spill store; operands = [vreg_being_spilled]
//   Op::Pseudo(PseudoOp::SpillLoad(slot))     - GPR spill load;  dst = reload VReg
//   Op::Pseudo(PseudoOp::XmmSpillStore(slot)) - XMM spill store; operands = [vreg_being_spilled]
//   Op::Pseudo(PseudoOp::XmmSpillLoad(slot))  - XMM spill load;  dst = reload VReg
//
// These are lowered to real MovMR/MovRM (GPR) or MovsdMR/MovsdRM (XMM) by the
// backend, or to MovdquMR/MovdquRM where the slot is sixteen bytes wide. The
// width is the slot's, recorded by `SlotAllocator` where the slot was minted --
// so every reload VReg minted here carries the type of the value it stands for,
// and a value spilled again in a later round is stored at the width it needs.

// ── Spill selection ────────────────────────────────────────────────────

/// Compute the live range length (definition to last use) for each VReg.
///
/// For each VReg index, scans instructions to find the defining position
/// (where `inst.dst == VReg(idx)`) and the last use position (last appearance
/// in any `inst.operands`). Range length = last_use - def_pos (or 1 if not found).
pub fn compute_live_range_length(insts: &[ScheduledInst]) -> BTreeMap<usize, usize> {
    let mut def_pos: BTreeMap<usize, usize> = BTreeMap::new();
    let mut last_use: BTreeMap<usize, usize> = BTreeMap::new();

    for (i, inst) in insts.iter().enumerate() {
        let dst_idx = inst.dst.0 as usize;
        def_pos.entry(dst_idx).or_insert(i);

        for &op in &inst.operands {
            let op_idx = op.0 as usize;
            last_use.insert(op_idx, i);
        }
    }

    let mut range_lengths = BTreeMap::new();
    let all_vregs: BTreeSet<usize> = def_pos.keys().chain(last_use.keys()).copied().collect();
    for idx in all_vregs {
        let dp = def_pos.get(&idx).copied().unwrap_or(0);
        let lu = last_use.get(&idx).copied().unwrap_or(dp);
        let len = if lu >= dp { lu - dp } else { 1 };
        range_lengths.insert(idx, len.max(1));
    }

    range_lengths
}

// ── Rematerialization check ────────────────────────────────────────────────────

/// Returns true if the VReg defined by `inst` can be rematerialized
/// (i.e., cheaply recomputed instead of spilled to memory).
pub fn is_rematerializable(inst: &ScheduledInst) -> bool {
    inst.op.is_rematerializable()
}

/// Collect the set of VRegs that are call arguments (operands of CallResult or
/// VoidCallBarrier instructions). These VRegs must NOT be rematerialized away
/// from their use position, because the call needs the value in a register at
/// the call point and rematerialization would shorten the live range past
/// call clobber points.
pub fn collect_call_arg_vregs(insts: &[ScheduledInst]) -> BTreeSet<usize> {
    let mut call_args = BTreeSet::new();
    for inst in insts {
        if inst.op.is_call() {
            for &op in &inst.operands {
                call_args.insert(op.0 as usize);
            }
        }
    }
    call_args
}

// ── Spill code insertion ──────────────────────────────────────────────

/// Insert spill/reload code for the given set of spilled VReg indices.
///
/// For each spilled VReg:
/// - If rematerializable (Iconst): re-emit the defining instruction before
///   each use as a new short-lived VReg (10.12 rematerialization).
/// - Otherwise: insert a SpillStore after the def, and a SpillLoad before
///   each use as a new short-lived VReg.
///
/// Returns a mapping from each original spilled VReg to the set of new
/// reload VRegs that replace its uses (one per use site).
///
/// `next_vreg` is updated to allocate new VReg indices.
pub fn insert_spills(
    insts: &mut Vec<ScheduledInst>,
    spilled: &BTreeSet<usize>,
    slots: &mut SlotAllocator,
    next_vreg: &mut u32,
    vreg_classes: &BTreeMap<VReg, crate::x86::reg::RegClass>,
    vreg_types: &mut BTreeMap<VReg, Type>,
) -> BTreeMap<VReg, Vec<VReg>> {
    if spilled.is_empty() {
        return BTreeMap::new();
    }
    let plan = SpillPlacement::plan(std::slice::from_ref(&*insts), spilled, slots, vreg_types);
    let mut reload_map = BTreeMap::new();
    plan.apply_to(insts, next_vreg, vreg_classes, vreg_types, &mut reload_map);
    reload_map
}

/// Spill every VReg in `spilled` across every block of a function.
///
/// The function-wide form of [`insert_spills`], and the difference is the whole
/// point: a slot is allocated **once per spilled VReg**, not once per block, and
/// the defining instruction a reload rematerializes from may live in a different
/// block than the use. Spilling per block with per-block slots would give one
/// value two cells and store it into the one nobody reads.
///
/// Spill-everywhere: a store after each def, a reload before each use, each
/// reload with a VReg of its own. What survives across a block boundary is the
/// slot, so the value stops being live-out and the next round's liveness sees
/// that without being told.
pub fn insert_spills_global(
    block_schedules: &mut [Vec<ScheduledInst>],
    spilled: &BTreeSet<usize>,
    slots: &mut SlotAllocator,
    next_vreg: &mut u32,
    vreg_classes: &BTreeMap<VReg, crate::x86::reg::RegClass>,
    vreg_types: &mut BTreeMap<VReg, Type>,
) {
    if spilled.is_empty() {
        return;
    }
    let plan = SpillPlacement::plan(block_schedules, spilled, slots, vreg_types);
    let mut reload_map = BTreeMap::new();
    for insts in block_schedules.iter_mut() {
        plan.apply_to(insts, next_vreg, vreg_classes, vreg_types, &mut reload_map);
    }
}

/// Route each of `targets` through a frame slot for the whole of its use at a
/// call, and report the fresh VReg standing for it there against its slot.
///
/// This is the relief for a call whose arguments outnumber the registers. Every
/// operand of a call barrier is read at one program point, so `n` arguments need
/// `n` registers there -- but a stack-position argument is only going to be
/// pushed, and `abi::setup_call_args` pushes it out of memory. Spilling cannot
/// help, because a reload lands immediately before the call and is live there
/// too; the value has to leave the register file entirely.
///
/// So: a store after the definition, and the barrier's operand replaced by a
/// fresh VReg that names the slot and nothing else. The original keeps its short
/// definition-to-store range and its register; the fresh one is defined nowhere,
/// used only here, and excluded from liveness by
/// [`super::liveness::compute_liveness_excluding`], so it claims no register at
/// the call and is not carried back to the function's entry for want of a
/// definition.
///
/// Changes nothing where the answer is empty.
///
/// `targets` must be VRegs the CFG passes only at stack positions
/// (`compile::precolor::stack_arg_vregs`): one that also reaches a register
/// position would have its operand replaced there too, where a register is
/// exactly what the ABI requires.
pub fn route_call_args_to_slots(
    block_schedules: &mut [Vec<ScheduledInst>],
    targets: &BTreeSet<VReg>,
    slots: &mut SlotAllocator,
    next_vreg: &mut u32,
    vreg_classes: &BTreeMap<VReg, crate::x86::reg::RegClass>,
    vreg_types: &mut BTreeMap<VReg, Type>,
) -> BTreeMap<VReg, u32> {
    let mut slot_of: BTreeMap<VReg, u32> = BTreeMap::new();
    let mut routed: BTreeMap<VReg, u32> = BTreeMap::new();
    // A value defined in no schedule has nothing to store, so routing it would
    // read a slot no instruction wrote. One no call reads has nothing to relieve:
    // the splitter gives a call a reload in place of the argument the CFG names.
    let insts = || block_schedules.iter().flatten();
    let defined: BTreeSet<VReg> = insts().map(|inst| inst.dst).collect();
    let passed: BTreeSet<VReg> = insts()
        .filter(|inst| inst.op.is_call())
        .flat_map(|inst| inst.operands.iter().copied())
        .collect();
    for &v in targets {
        if defined.contains(&v) && passed.contains(&v) {
            let bytes = slot_bytes(v, vreg_types);
            slot_of.insert(v, slots.alloc_bytes(SlotOwner::Allocator, bytes));
        }
    }
    if slot_of.is_empty() {
        return routed;
    }

    for insts in block_schedules.iter_mut() {
        let old = std::mem::take(insts);
        let mut new_insts: Vec<ScheduledInst> = Vec::with_capacity(old.len() + slot_of.len());
        // Stores wait for the projections beside a value to be over: a division's
        // second result is still in RAX or RDX while the first is taken out.
        let mut stores: Vec<ScheduledInst> = Vec::new();
        for mut inst in old {
            if !inst.op.is_projection() {
                new_insts.append(&mut stores);
            }
            let is_call = inst.op.is_call();
            if is_call {
                // One fresh VReg per occurrence: two arguments of one call can
                // name the same value, and each is a separate position the
                // lowering resolves on its own.
                for op in inst.operands.iter_mut() {
                    if let Some(&slot) = slot_of.get(op) {
                        let stand_in = VReg(*next_vreg);
                        *next_vreg += 1;
                        carry_vreg_type(vreg_types, *op, stand_in);
                        routed.insert(stand_in, slot);
                        *op = stand_in;
                    }
                }
            }
            let stored = inst.dst;
            new_insts.push(inst);
            if let Some(&slot) = slot_of.get(&stored) {
                let class = class_of(vreg_classes, stored);
                let store_op = Op::Pseudo(PseudoOp::spill_store(slot, class));
                let sink = VReg(*next_vreg);
                *next_vreg += 1;
                stores.push(ScheduledInst {
                    op: store_op,
                    dst: sink,
                    operands: vec![stored],
                    line: Line::NONE,
                });
            }
        }
        new_insts.append(&mut stores);
        *insts = new_insts;
    }
    routed
}

/// What spilling a set of VRegs needs decided once, before any list is rewritten:
/// which are recomputed at each use, and which slot each of the others takes.
struct SpillPlacement<'a> {
    spilled: &'a BTreeSet<usize>,
    /// The instruction re-emitted at each use, for a VReg whose every
    /// definition is that instruction. Coalescing gives a VReg several
    /// definitions -- a constant and the two-address add that updates it are
    /// one -- and such a value is whichever ran last, which no single one of
    /// them recomputes.
    remat: BTreeMap<usize, ScheduledInst>,
    vreg_to_slot: BTreeMap<usize, u32>,
}

impl<'a> SpillPlacement<'a> {
    fn plan(
        block_schedules: &[Vec<ScheduledInst>],
        spilled: &'a BTreeSet<usize>,
        slots: &mut SlotAllocator,
        vreg_types: &BTreeMap<VReg, Type>,
    ) -> Self {
        // Call-arg VRegs must NOT be rematerialized even where the defining op
        // is an Iconst or a StackAddr: the value has to be live at the call
        // point, and rematerializing shortens its range past the clobber.
        let mut call_arg_vregs: BTreeSet<usize> = BTreeSet::new();
        for insts in block_schedules {
            call_arg_vregs.extend(collect_call_arg_vregs(insts));
        }

        let mut defined: BTreeSet<usize> = BTreeSet::new();
        let mut remat: BTreeMap<usize, ScheduledInst> = BTreeMap::new();
        for inst in block_schedules.iter().flatten() {
            let idx = inst.dst.0 as usize;
            if !spilled.contains(&idx) {
                continue;
            }
            if defined.insert(idx) {
                if is_rematerializable(inst) && !call_arg_vregs.contains(&idx) {
                    remat.insert(idx, inst.clone());
                }
            } else if remat
                .get(&idx)
                .is_some_and(|first| first.op != inst.op || first.operands != inst.operands)
            {
                remat.remove(&idx);
            }
        }

        // One slot per spilled VReg that needs one, for the whole function.
        let mut vreg_to_slot: BTreeMap<usize, u32> = BTreeMap::new();
        for &idx in spilled {
            if defined.contains(&idx) && !remat.contains_key(&idx) {
                let bytes = slot_bytes(VReg(idx as u32), vreg_types);
                let slot = slots.alloc_bytes(SlotOwner::Allocator, bytes);
                vreg_to_slot.insert(idx, slot);
            }
        }

        SpillPlacement {
            spilled,
            remat,
            vreg_to_slot,
        }
    }
}

impl SpillPlacement<'_> {
    /// Rewrite one instruction list: a reload before each use, a store after
    /// each def.
    fn apply_to(
        &self,
        insts: &mut Vec<ScheduledInst>,
        next_vreg: &mut u32,
        vreg_classes: &BTreeMap<VReg, crate::x86::reg::RegClass>,
        vreg_types: &mut BTreeMap<VReg, Type>,
        reload_map: &mut BTreeMap<VReg, Vec<VReg>>,
    ) {
        let spilled = self.spilled;
        let remat = &self.remat;
        let vreg_to_slot = &self.vreg_to_slot;

        // We need to process the instruction list and insert spill/reload code.
        // We do a single pass, building a new instruction list.
        let old_insts = std::mem::take(insts);
        let mut new_insts: Vec<ScheduledInst> = Vec::with_capacity(old_insts.len() * 2);

        // The reload each spilled VReg is being held in, and the instruction that
        // last read it -- for as long as reusing it is free.
        //
        // Spill-everywhere reloads before every use, so a value read at three
        // consecutive instructions is loaded three times into three registers,
        // and the second and third loads read a slot nothing has written since
        // the first.
        //
        // **Reuse only across contiguous uses, and that bound is the whole
        // safety argument.** Three reloads covering three consecutive points hold
        // one register at each of those points; one reload spanning them holds
        // one register at each of those points too. The pressure is identical and
        // two loads are gone, so the trade is not a trade. Let a gap in and it
        // becomes one: the reload is then live over instructions that did not
        // need it, which is pressure this pass has no model of, and the value
        // being lengthened is *already* a spilled one -- the allocator's only
        // remedy is to spill it again, which cannot help. Unbounded reuse cost
        // `regalloc/verify_register_sharing_xmm12.c` its compile, at
        // `xmm_overshoot=1` after ten spill rounds.
        //
        // A store to the same slot ends that slot's run for the ordinary reason,
        // and a call ends every run: surviving one costs a callee-saved register
        // or a second spill.
        let mut held: BTreeMap<usize, (VReg, usize)> = BTreeMap::new();

        // As in `route_call_args_to_slots`, stores wait for the projections to be over.
        // One that reads a spilled value is about to reload it, so its store goes first.
        let mut stores: Vec<ScheduledInst> = Vec::new();

        for (inst_idx, mut inst) in old_insts.into_iter().enumerate() {
            let reloads = |v: &VReg| spilled.contains(&(v.0 as usize));
            if !inst.op.is_projection() || inst.operands.iter().any(reloads) {
                new_insts.append(&mut stores);
            }
            // Read before the operands are rewritten, acted on after the
            // instruction is emitted: a call's *own* argument reloads land ahead
            // of it and are live at it rather than across it, so they may still
            // reuse. What may not is anything held on the far side.
            let ends_runs = inst.op.is_call();
            // Before this instruction, insert reloads for any spilled operands.
            //
            // One per (instruction, spilled VReg), not one per occurrence: every
            // operand of an instruction is read at the same point, so a value
            // named twice needs one register holding it, not two. A fresh VReg
            // per occurrence puts k copies of one value live at one program
            // point, and a terminator's argument list names the same value as
            // several block arguments routinely.
            let mut reloaded_here: BTreeMap<usize, VReg> = BTreeMap::new();
            let mut new_operands = Vec::with_capacity(inst.operands.len());
            for &op in &inst.operands {
                let op_idx = op.0 as usize;
                if spilled.contains(&op_idx) {
                    if let Some(&already) = reloaded_here.get(&op_idx) {
                        new_operands.push(already);
                        continue;
                    }
                    let reload_vreg = if let Some(def) = remat.get(&op_idx) {
                        // Rematerialization: re-emit the defining instruction.
                        let new_vreg = VReg(*next_vreg);
                        *next_vreg += 1;
                        carry_vreg_type(vreg_types, op, new_vreg);
                        let remat_inst = ScheduledInst {
                            op: def.op.clone(),
                            dst: new_vreg,
                            operands: def.operands.clone(),
                            line: Line::NONE,
                        };
                        new_insts.push(remat_inst);
                        new_vreg
                    } else if let Some(&(held_vreg, last_use)) = held.get(&op_idx)
                        && inst_idx <= last_use + 1
                    {
                        // Contiguous with the last read, so extending the reload
                        // to cover this one adds no pressure at any point.
                        held.insert(op_idx, (held_vreg, inst_idx));
                        held_vreg
                    } else {
                        let slot = *vreg_to_slot.get(&op_idx).unwrap_or_else(|| {
                            panic!("{op:?} is spilled with no slot and cannot be recomputed")
                        });
                        let new_vreg = VReg(*next_vreg);
                        *next_vreg += 1;
                        carry_vreg_type(vreg_types, op, new_vreg);
                        let class = class_of(vreg_classes, op);
                        let load_op = Op::Pseudo(PseudoOp::spill_load(slot, class));
                        let load_inst = ScheduledInst {
                            op: load_op,
                            dst: new_vreg,
                            operands: vec![],
                            line: Line::NONE,
                        };
                        new_insts.push(load_inst);
                        reload_map.entry(op).or_default().push(new_vreg);
                        held.insert(op_idx, (new_vreg, inst_idx));
                        new_vreg
                    };
                    reloaded_here.insert(op_idx, reload_vreg);
                    new_operands.push(reload_vreg);
                } else {
                    new_operands.push(op);
                }
            }
            inst.operands = new_operands;

            let dst_idx = inst.dst.0 as usize;
            let is_spill_def = spilled.contains(&dst_idx);

            // A rematerialized VReg's definitions go: its uses read fresh copies.
            if !remat.contains_key(&dst_idx) {
                new_insts.push(inst);
            }

            // After the def of a spilled VReg, insert a SpillStore (if not remat).
            if is_spill_def && let Some(&slot) = vreg_to_slot.get(&dst_idx) {
                let spilled_vreg = VReg(dst_idx as u32);
                let class = class_of(vreg_classes, spilled_vreg);
                let store_op = Op::Pseudo(PseudoOp::spill_store(slot, class));
                let dummy_dst = VReg(*next_vreg);
                *next_vreg += 1;
                let store_inst = ScheduledInst {
                    op: store_op,
                    dst: dummy_dst,
                    operands: vec![spilled_vreg],
                    line: Line::NONE,
                };
                stores.push(store_inst);
                // The slot has a new value and the register holding the old one
                // is no longer it.
                held.remove(&dst_idx);
            }

            if ends_runs {
                held.clear();
            }
        }

        new_insts.append(&mut stores);
        *insts = new_insts;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::op::{MachOp, Op, PureOp};
    use crate::ir::types::Type;

    fn iconst_inst(dst: u32, val: i64) -> ScheduledInst {
        ScheduledInst {
            op: Op::Pure(PureOp::Iconst(val, Type::I64)),
            dst: VReg(dst),
            operands: vec![],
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

    // A constant and the two-address add that updates it, coalesced into one
    // VReg: re-emitting the constant at the use after the add would lose the
    // add, so both definitions are stored and both uses reload.
    #[test]
    fn several_definitions_are_not_rematerialized() {
        for constant_last in [false, true] {
            let mut blocks = vec![
                vec![iconst_inst(0, -46)],
                vec![
                    ScheduledInst {
                        op: Op::Pure(PureOp::Proj0),
                        dst: VReg(0),
                        operands: vec![VReg(0)],
                        line: Line::NONE,
                    },
                    use_inst(1, 0),
                ],
            ];
            if constant_last {
                blocks.reverse();
            }
            let mut next_vreg = 100;
            insert_spills_global(
                &mut blocks,
                &BTreeSet::from([0]),
                &mut SlotAllocator::new(),
                &mut next_vreg,
                &BTreeMap::new(),
                &mut BTreeMap::new(),
            );
            let count =
                |wanted: fn(&Op) -> bool| blocks.iter().flatten().filter(|i| wanted(&i.op)).count();
            assert_eq!(count(|op| matches!(op, Op::Pure(PureOp::Iconst(..)))), 1);
            assert_eq!(
                count(|op| matches!(op, Op::Pseudo(PseudoOp::SpillStore(_)))),
                2
            );
            assert_eq!(
                count(|op| matches!(op, Op::Pseudo(PseudoOp::SpillLoad(_)))),
                2
            );
        }
    }

    /// The splitter gave the call `v1` in place of the `v0` the CFG names.
    #[test]
    fn routing_an_argument_no_call_reads_changes_nothing() {
        let call = ScheduledInst {
            op: Op::Pseudo(PseudoOp::VoidCallBarrier),
            dst: VReg(2),
            operands: vec![VReg(1)],
            line: Line::NONE,
        };
        let before = vec![vec![iconst_inst(0, 5), iconst_inst(1, 5), call]];
        let route = |target: u32| {
            let (mut blocks, mut slots) = (before.clone(), SlotAllocator::new());
            let routed = route_call_args_to_slots(
                &mut blocks,
                &BTreeSet::from([VReg(target)]),
                &mut slots,
                &mut 100,
                &BTreeMap::new(),
                &mut BTreeMap::new(),
            );
            (routed.len(), blocks[0].len(), slots.count())
        };
        assert_eq!(route(0), (0, 3, 0));
        assert_eq!(route(1), (1, 4, 1));
    }

    /// A division's second result is still in RAX or RDX while the first is taken out,
    /// so a store of the first may not come between them.
    #[test]
    fn a_store_waits_for_the_other_result_of_a_division() {
        let inst = |op, dst, operands: &[u32]| ScheduledInst {
            op,
            dst: VReg(dst),
            operands: operands.iter().map(|&v| VReg(v)).collect(),
            line: Line::NONE,
        };
        let block = vec![
            iconst_inst(0, 5),
            inst(Op::Mach(MachOp::X86Idiv(Type::I32)), 1, &[0, 0]),
            inst(Op::Pure(PureOp::Proj1), 2, &[1]),
            inst(Op::Pure(PureOp::Proj0), 3, &[1]),
            inst(Op::Pseudo(PseudoOp::VoidCallBarrier), 4, &[2, 3]),
        ];
        let stores_at = |block: &[ScheduledInst]| -> Vec<usize> {
            let at = |(i, inst): (usize, &ScheduledInst)| inst.op.is_spill_store().then_some(i);
            block.iter().enumerate().filter_map(at).collect()
        };

        let (mut blocks, mut slots) = (vec![block.clone()], SlotAllocator::new());
        route_call_args_to_slots(
            &mut blocks,
            &BTreeSet::from([VReg(2)]),
            &mut slots,
            &mut 100,
            &BTreeMap::new(),
            &mut BTreeMap::new(),
        );
        assert_eq!(stores_at(&blocks[0]), [4]);

        let mut blocks = vec![block];
        insert_spills_global(
            &mut blocks,
            &BTreeSet::from([2]),
            &mut SlotAllocator::new(),
            &mut 100,
            &BTreeMap::new(),
            &mut BTreeMap::new(),
        );
        assert_eq!(stores_at(&blocks[0]), [4]);
    }

    /// A projection of a spilled pair reloads it, from a slot written by then.
    #[test]
    fn a_store_does_not_wait_for_a_projection_that_reloads_it() {
        let inst = |op, dst, operands: &[u32]| ScheduledInst {
            op,
            dst: VReg(dst),
            operands: operands.iter().map(|&v| VReg(v)).collect(),
            line: Line::NONE,
        };
        let mut blocks = vec![vec![
            iconst_inst(0, 5),
            inst(Op::Mach(MachOp::X86Add), 1, &[0, 0]),
            inst(Op::Pure(PureOp::Proj0), 2, &[1]),
        ]];
        insert_spills_global(
            &mut blocks,
            &BTreeSet::from([1]),
            &mut SlotAllocator::new(),
            &mut 100,
            &BTreeMap::new(),
            &mut BTreeMap::new(),
        );
        let ops: Vec<&Op> = blocks[0].iter().map(|inst| &inst.op).collect();
        assert!(ops[2].is_spill_store(), "{ops:?}");
        assert!(
            matches!(ops[3], Op::Pseudo(PseudoOp::SpillLoad(_))),
            "{ops:?}"
        );
    }

    // SpillStore is inserted after def, SpillLoad before each use.
    #[test]
    fn spill_store_and_load_inserted() {
        // v0 = iconst (non-trivial, we need a non-Iconst def for spill store)
        // simulate by using a two-operand inst as def.
        // Actually let's use: v0 = proj0(v_dummy), v1 = use(v0), v2 = use(v0)
        let insts_base = vec![
            ScheduledInst {
                op: Op::Pure(PureOp::Proj0),
                dst: VReg(0),
                operands: vec![VReg(99)], // dummy operand
                line: Line::NONE,
            },
            use_inst(1, 0),
            use_inst(2, 0),
        ];

        let mut insts = insts_base;
        let mut spilled = BTreeSet::new();
        spilled.insert(0usize); // spill v0
        let mut slots = SlotAllocator::new();
        let mut next_vreg = 100u32;

        insert_spills(
            &mut insts,
            &spilled,
            &mut slots,
            &mut next_vreg,
            &BTreeMap::new(),
            &mut BTreeMap::new(),
        );

        assert_eq!(slots.count(), 1);

        // There should be a SpillStore after inst 0.
        let store_pos = insts
            .iter()
            .position(|i| i.op.is_spill_store())
            .expect("SpillStore must be present");
        let def_pos = insts
            .iter()
            .position(|i| i.dst == VReg(0))
            .expect("original def must be present");
        assert!(
            store_pos > def_pos,
            "SpillStore must come after def: store={store_pos} def={def_pos}"
        );

        // One SpillLoad, not one per use: the two uses are at consecutive
        // instructions, so one reload spanning them holds a register at exactly
        // the points two reloads would have.
        let load_count = insts
            .iter()
            .filter(|i| matches!(i.op, Op::Pseudo(PseudoOp::SpillLoad(_))))
            .count();
        assert_eq!(load_count, 1, "contiguous uses share one SpillLoad");
    }

    /// The contiguity bound, from the other side: a use separated from the last
    /// one reloads again rather than holding a register over the gap.
    ///
    /// This is the half that keeps the reuse pressure-neutral. Without it the
    /// reload is live across instructions that never needed it, and the value
    /// being lengthened is already spilled -- so the allocator's only remedy is
    /// to spill it again. Measured, that cost
    /// `regalloc/verify_register_sharing_xmm12.c` its compile.
    #[test]
    fn a_gap_between_uses_reloads_again() {
        let mut insts = vec![
            ScheduledInst {
                op: Op::Pure(PureOp::Proj0),
                dst: VReg(0),
                operands: vec![VReg(99)],
                line: Line::NONE,
            },
            use_inst(1, 0),
            // Names something else entirely, so the run ends here.
            use_inst(2, 99),
            use_inst(3, 0),
        ];
        let mut spilled = BTreeSet::new();
        spilled.insert(0usize);
        let mut slots = SlotAllocator::new();
        let mut next_vreg = 100u32;

        insert_spills(
            &mut insts,
            &spilled,
            &mut slots,
            &mut next_vreg,
            &BTreeMap::new(),
            &mut BTreeMap::new(),
        );

        let load_count = insts
            .iter()
            .filter(|i| matches!(i.op, Op::Pseudo(PseudoOp::SpillLoad(_))))
            .count();
        assert_eq!(
            load_count, 2,
            "a gap ends the run, so the second use reloads"
        );
    }

    // loop-depth penalty — VReg inside a loop is preferred to NOT be spilled.
    //
    // Given two candidates with equal next-use distance but different loop depths,
    // the one outside the loop (depth=0) should be spilled before the loop-body one.

    // Rematerialization: Iconst is re-emitted before each use, no SpillStore.
    #[test]
    fn rematerialization_no_store() {
        let mut insts = vec![
            iconst_inst(0, 42), // v0 = iconst(42)
            use_inst(1, 0),     // v1 = use(v0)
            use_inst(2, 0),     // v2 = use(v0)
        ];
        let mut spilled = BTreeSet::new();
        spilled.insert(0usize);
        let mut slots = SlotAllocator::new();
        let mut next_vreg = 10u32;

        insert_spills(
            &mut insts,
            &spilled,
            &mut slots,
            &mut next_vreg,
            &BTreeMap::new(),
            &mut BTreeMap::new(),
        );

        // No SpillStore: constants are rematerializable.
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i.op, Op::Pseudo(PseudoOp::SpillStore(_)))),
            "no SpillStore for rematerializable Iconst"
        );
        // No SpillLoad either: replaced by re-emitted Iconst.
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i.op, Op::Pseudo(PseudoOp::SpillLoad(_)))),
            "no SpillLoad for rematerializable Iconst"
        );
        assert_eq!(slots.count(), 0);
    }

    // XMM VReg spill inserts XMM-specific markers (not GPR markers).
    //
    // When a VReg is classified as XMM (via vreg_classes), insert_spills must
    // emit XMM_SPILL_STORE_TYPE / XMM_SPILL_LOAD_TYPE sentinels instead of the
    // GPR sentinels. The compile.rs lowering then emits MOVSD instead of MOV.
    #[test]
    fn xmm_spill_uses_xmm_markers() {
        use crate::x86::reg::RegClass;

        // Simulate an XMM VReg: v0 = Proj0 (non-remat, will be spilled).
        // v1 = use(v0); v2 = use(v0)
        let mut insts = vec![
            ScheduledInst {
                op: Op::Pure(PureOp::Proj0),
                dst: VReg(0),
                operands: vec![VReg(99)],
                line: Line::NONE,
            },
            use_inst(1, 0),
            use_inst(2, 0),
        ];

        let mut spilled = BTreeSet::new();
        spilled.insert(0usize);
        let mut slots = SlotAllocator::new();
        let mut next_vreg = 100u32;

        // Mark v0 as XMM class.
        let mut vreg_classes = BTreeMap::new();
        vreg_classes.insert(VReg(0), RegClass::XMM);

        insert_spills(
            &mut insts,
            &spilled,
            &mut slots,
            &mut next_vreg,
            &vreg_classes,
            &mut BTreeMap::new(),
        );

        // There should be an XMM SpillStore (not a GPR SpillStore).
        assert!(
            insts
                .iter()
                .any(|i| matches!(i.op, Op::Pseudo(PseudoOp::XmmSpillStore(_)))),
            "XMM VReg spill must produce XMM_SPILL_STORE_TYPE marker"
        );
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i.op, Op::Pseudo(PseudoOp::SpillStore(_)))),
            "XMM VReg spill must NOT produce GPR SPILL_STORE_TYPE marker"
        );

        // One XMM SpillLoad: the uses are contiguous, so they share the reload.
        // What this test is for is the marker being the XMM one, not the count.
        let xmm_load_count = insts
            .iter()
            .filter(|i| matches!(i.op, Op::Pseudo(PseudoOp::XmmSpillLoad(_))))
            .count();
        assert_eq!(xmm_load_count, 1, "contiguous uses share one XMM SpillLoad");
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i.op, Op::Pseudo(PseudoOp::SpillLoad(_)))),
            "XMM VReg spill must NOT produce GPR SPILL_LOAD_TYPE marker"
        );
    }

    // Two candidates with same next-use but different degree*range. The one with
    // higher degree*range_length should be selected (more pressure relief).

    // Best candidate by score is in excluded set, verify next-best is chosen.
}
