//! Jumps between laid out blocks: threaded through empty blocks, replaced by the
//! return they lead to, or removed when they go to the next instruction.

use crate::emit::lines::LinedInst;
use std::collections::BTreeMap;

use crate::ir::function::Function;
use crate::x86::encode::inst_size;
use crate::x86::inst::{LabelId, MachInst};

use super::BlockItem;

/// Rewrite branch targets to skip through empty trampoline blocks.
///
/// A block is "empty" if its items contain only a single `Jmp { target }` (no phi
/// copies, no labels). For any such block, we record `block_id -> target` and then
/// rewrite every jump and table entry that points to it to go directly to the final
/// destination. Repeated until no changes occur (handles chains).
pub(super) fn thread_branches(
    block_items: &mut [Vec<BlockItem>],
    func: &Function,
    layout_order: &[usize],
) {
    loop {
        // Build a map: block_id -> jump_target for blocks that are just a Jmp.
        let mut redirect: BTreeMap<LabelId, LabelId> = BTreeMap::new();
        for (layout_pos, items) in block_items.iter().enumerate() {
            let block_id = func.blocks[layout_order[layout_pos]].id as LabelId;
            // Count real instructions (not BindLabel).
            let real: Vec<&MachInst> = items
                .iter()
                .filter_map(|item| {
                    if let BlockItem::Inst(inst, _) = item {
                        Some(inst)
                    } else {
                        None
                    }
                })
                .collect();
            if real.len() == 1
                && let MachInst::Jmp { target } = real[0]
            {
                redirect.insert(block_id, *target);
            }
        }

        if redirect.is_empty() {
            break;
        }

        // Resolve chains: if A -> B -> C, make A -> C directly.
        let keys: Vec<LabelId> = redirect.keys().copied().collect();
        for k in keys {
            let mut dest = redirect[&k];
            let mut seen = std::collections::BTreeSet::new();
            seen.insert(k);
            while let Some(&next) = redirect.get(&dest) {
                if seen.contains(&next) {
                    break; // cycle guard
                }
                seen.insert(dest);
                dest = next;
            }
            redirect.insert(k, dest);
        }

        // Rewrite the targets in all blocks. A rewrite that lands on the
        // target the jump already had is not a change: a cycle of trampolines
        // redirects onto itself, and counting that as progress means the outer
        // loop rebuilds the same map forever.
        let mut changed = false;
        for items in block_items.iter_mut() {
            for item in items.iter_mut() {
                let BlockItem::Inst(inst, _) = item else {
                    continue;
                };
                for target in inst.jump_targets_mut() {
                    if let Some(&new_target) = redirect.get(target)
                        && new_target != *target
                    {
                        *target = new_target;
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            break;
        }
    }
}

/// The most bytes a function's way out may take and still be copied over a jump
/// to it, the epilogue included. A copy costs its size less the jump's two
/// bytes in instruction cache; sixteen is one fetch window.
const MAX_RETURN_TAIL_BYTES: usize = 16;

/// Replace a jump to a short block that returns with a copy of that block.
///
/// The arm of a branch that is laid out of line has nothing to fall into, so it
/// jumps back to where the arms join. When all that is left there is an
/// instruction or two and the return, the copy saves a taken branch on that
/// path and each arm's `ret` follows straight from its own code.
///
/// `epilogue_size` is what a `Ret` comes to in this function, frame teardown
/// and callee-saved restores included. `has_ymm` is as for [`inst_size`].
pub(super) fn duplicate_return_tails(
    block_items: &mut [Vec<BlockItem>],
    func: &Function,
    layout_order: &[usize],
    epilogue_size: usize,
    has_ymm: bool,
) {
    let mut tails: BTreeMap<LabelId, Vec<LinedInst>> = BTreeMap::new();
    for (items, &block) in block_items.iter().zip(layout_order) {
        let insts: Option<Vec<LinedInst>> = items
            .iter()
            .map(|item| match item {
                BlockItem::Inst(MachInst::Jmp { .. } | MachInst::Jcc { .. }, _) => None,
                BlockItem::Inst(inst, line) => Some((inst.clone(), *line)),
                BlockItem::BindLabel(_) => None,
            })
            .collect();
        let Some(insts) = insts else { continue };
        let Some(((MachInst::Ret, _), body)) = insts.split_last() else {
            continue;
        };
        let size = body
            .iter()
            .map(|(inst, _)| inst_size(inst, has_ymm))
            .sum::<usize>()
            + epilogue_size;
        if size <= MAX_RETURN_TAIL_BYTES {
            tails.insert(func.blocks[block].id as LabelId, insts);
        }
    }
    for items in block_items {
        if let Some(BlockItem::Inst(MachInst::Jmp { target }, _)) = items.last()
            && let Some(tail) = tails.get(target)
        {
            items.pop();
            items.extend(
                tail.iter()
                    .cloned()
                    .map(|(inst, line)| BlockItem::Inst(inst, line)),
            );
            crate::trace::fired("tail-dup");
        }
    }
}

/// Delete a jump whose target is the instruction that already follows it.
///
/// `lower_terminator` omits a jump to the block that comes next in emission
/// order, but that is only the one-step case. A jump can become a fallthrough
/// afterwards: `thread_branches` retargets a jump onto a trampoline's
/// destination, and a run of blocks that emit nothing can sit between a block
/// and the block it names. Both leave a jump over zero bytes.
///
/// The scan is over emission order, so a label bound after the jump with no
/// instruction in between names the same point the jump would reach. A `Jcc`
/// counts for the same reason a `Jmp` does: control continues at the next
/// instruction whether it is taken or not.
pub(super) fn remove_fallthrough_jumps(
    block_items: &mut [Vec<BlockItem>],
    func: &Function,
    layout_order: &[usize],
) {
    // Backwards, so a jump made redundant by a later deletion is seen in the
    // same pass: what follows a jump can only shrink.
    for layout_pos in (0..block_items.len()).rev() {
        for item_idx in (0..block_items[layout_pos].len()).rev() {
            let BlockItem::Inst(MachInst::Jmp { target } | MachInst::Jcc { target, .. }, _) =
                block_items[layout_pos][item_idx]
            else {
                continue;
            };
            if binds_at_next_instruction(
                block_items,
                func,
                layout_order,
                layout_pos,
                item_idx,
                target,
            ) {
                block_items[layout_pos].remove(item_idx);
            }
        }
    }
}

/// True when `target` is bound at the first instruction after the item at
/// (`layout_pos`, `item_idx`), with only label bindings in between.
fn binds_at_next_instruction(
    block_items: &[Vec<BlockItem>],
    func: &Function,
    layout_order: &[usize],
    layout_pos: usize,
    item_idx: usize,
    target: LabelId,
) -> bool {
    let binds = |items: &[BlockItem]| -> Option<bool> {
        for item in items {
            match item {
                BlockItem::BindLabel(label) if *label == target => return Some(true),
                BlockItem::BindLabel(_) => {}
                BlockItem::Inst(..) => return Some(false),
            }
        }
        None
    };

    if let Some(found) = binds(&block_items[layout_pos][item_idx + 1..]) {
        return found;
    }
    for next_pos in layout_pos + 1..block_items.len() {
        // A block's own label is bound before its first item.
        if func.blocks[layout_order[next_pos]].id as LabelId == target {
            return true;
        }
        if let Some(found) = binds(&block_items[next_pos]) {
            return found;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::condcode::CondCode;
    use crate::ir::effectful::BlockId;
    use crate::ir::function::BasicBlock;
    use crate::ir::source::Line;
    use crate::test_utils::{function, ret};
    use crate::x86::inst::{OpSize, Operand};
    use crate::x86::reg::Reg;

    /// Blocks 0..n with ids equal to indices, which is what lets `layout_order` be
    /// the identity below and a `LabelId` be a block index.
    fn func_of(n: usize) -> Function {
        let block = |i| BasicBlock {
            ops: vec![ret()],
            ..BasicBlock::new(i as BlockId, vec![])
        };
        function("f", (0..n).map(block).collect())
    }

    fn jmp(target: LabelId) -> BlockItem {
        BlockItem::Inst(MachInst::Jmp { target }, Line::NONE)
    }

    fn mov() -> BlockItem {
        BlockItem::Inst(
            MachInst::MovRR {
                size: OpSize::S64,
                dst: Operand::Reg(Reg::RAX),
                src: Operand::Reg(Reg::RCX),
            },
            Line::NONE,
        )
    }

    /// The instruction count of each block after `duplicate_return_tails`.
    fn duplicated(mut items: Vec<Vec<BlockItem>>, epilogue_size: usize) -> Vec<usize> {
        let func = func_of(items.len());
        let layout: Vec<usize> = (0..items.len()).collect();
        duplicate_return_tails(&mut items, &func, &layout, epilogue_size, true);
        items.iter().map(Vec::len).collect()
    }

    fn jump_to_a_return() -> Vec<Vec<BlockItem>> {
        let ret = BlockItem::Inst(MachInst::Ret, Line::NONE);
        vec![vec![mov(), jmp(1)], vec![mov(), ret]]
    }

    #[test]
    fn a_jump_to_a_short_return_becomes_the_return() {
        assert_eq!(duplicated(jump_to_a_return(), 1), [3, 2]);
    }

    /// Its size is known only for a function with 32-byte vectors.
    #[test]
    fn a_tail_that_takes_the_lower_half_of_a_vector_is_copied() {
        let low = MachInst::YmmLow {
            dst: Operand::Reg(Reg::XMM0),
            src: Operand::Reg(Reg::XMM1),
        };
        let ret = BlockItem::Inst(MachInst::Ret, Line::NONE);
        let items = vec![
            vec![mov(), jmp(1)],
            vec![BlockItem::Inst(low, Line::NONE), ret],
        ];
        assert_eq!(duplicated(items, 1), [3, 2]);
    }

    #[test]
    fn a_return_with_a_long_epilogue_is_jumped_to() {
        assert_eq!(
            duplicated(jump_to_a_return(), MAX_RETURN_TAIL_BYTES),
            [2, 2]
        );
    }

    #[test]
    fn a_jump_to_a_block_that_does_not_return_is_kept() {
        let ret = BlockItem::Inst(MachInst::Ret, Line::NONE);
        let items = vec![
            vec![mov(), jmp(1)],
            vec![mov(), jmp(2)],
            vec![mov(), mov(), ret],
        ];
        // Only the second block jumps to one that does.
        assert_eq!(duplicated(items, 1), [2, 4, 3]);
    }

    /// `thread_branches` over blocks in index order, returning the target of
    /// each block's jump.
    fn thread(mut items: Vec<Vec<BlockItem>>) -> Vec<Option<LabelId>> {
        let func = func_of(items.len());
        let rpo: Vec<usize> = (0..items.len()).collect();
        thread_branches(&mut items, &func, &rpo);
        items
            .iter()
            .map(|block| {
                block.iter().find_map(|item| match item {
                    BlockItem::Inst(MachInst::Jmp { target }, _) => Some(*target),
                    _ => None,
                })
            })
            .collect()
    }

    /// A chain of trampolines collapses in one call: every jump into it lands on
    /// the block that does real work, not on the next hop.
    #[test]
    fn a_chain_of_empty_blocks_is_threaded_to_its_end() {
        let targets = thread(vec![
            vec![jmp(1)],
            vec![jmp(2)],
            vec![jmp(3)],
            vec![BlockItem::BindLabel(3), mov()],
        ]);
        assert_eq!(targets[0], Some(3));
        assert_eq!(targets[1], Some(3));
    }

    /// A `Jcc` is threaded exactly as a `Jmp` is; both name a block, and a block
    /// that only jumps on is not a destination either way.
    #[test]
    fn a_conditional_target_is_threaded_too() {
        let mut items = vec![
            vec![BlockItem::Inst(
                MachInst::Jcc {
                    cc: CondCode::Ne,
                    target: 1,
                },
                Line::NONE,
            )],
            vec![jmp(2)],
            vec![mov()],
        ];
        let func = func_of(3);
        thread_branches(&mut items, &func, &[0, 1, 2]);
        assert!(matches!(
            items[0][0],
            BlockItem::Inst(MachInst::Jcc { target: 2, .. }, _),
        ));
    }

    /// Only a block whose whole body is one jump is a trampoline. A block that
    /// carries a phi copy has work to do, so a jump to it must survive.
    #[test]
    fn a_block_that_does_work_is_not_threaded_through() {
        let targets = thread(vec![vec![jmp(1)], vec![mov(), jmp(2)], vec![mov()]]);
        assert_eq!(targets[0], Some(1));
    }

    /// A loop of empty blocks is a cycle in the redirect map, and resolving it
    /// must terminate rather than chase the cycle forever.
    #[test]
    fn a_cycle_of_empty_blocks_terminates() {
        let targets = thread(vec![vec![jmp(1)], vec![jmp(2)], vec![jmp(1)]]);
        assert!(targets[0].is_some());
    }

    /// `remove_fallthrough_jumps` over blocks in index order, returning the
    /// instruction count of each block.
    fn fallthrough(items: &mut [Vec<BlockItem>]) -> Vec<usize> {
        let func = func_of(items.len());
        let rpo: Vec<usize> = (0..items.len()).collect();
        remove_fallthrough_jumps(items, &func, &rpo);
        items
            .iter()
            .map(|block| {
                block
                    .iter()
                    .filter(|item| matches!(item, BlockItem::Inst(..)))
                    .count()
            })
            .collect()
    }

    /// A jump to the block that comes next emits no bytes and moves nothing.
    #[test]
    fn a_jump_to_the_following_block_is_deleted() {
        let counts = fallthrough(&mut [vec![mov(), jmp(1)], vec![mov()]]);
        assert_eq!(counts, vec![1, 1]);
    }

    /// Blocks that emit nothing lie between a jump and its target without
    /// separating them, so the jump is still a fallthrough.
    #[test]
    fn empty_blocks_between_a_jump_and_its_target_do_not_save_it() {
        let counts = fallthrough(&mut [vec![jmp(3)], vec![], vec![], vec![mov()]]);
        assert_eq!(counts, vec![0, 0, 0, 1]);
    }

    /// A jump over a block that emits an instruction goes somewhere.
    #[test]
    fn a_jump_over_real_work_is_kept() {
        let counts = fallthrough(&mut [vec![jmp(2)], vec![mov()], vec![mov()]]);
        assert_eq!(counts, vec![1, 1, 1]);
    }

    /// A conditional jump continues at the next instruction whether it is taken
    /// or not, so one that names that instruction is deleted too.
    #[test]
    fn a_conditional_jump_to_the_next_instruction_is_deleted() {
        let counts = fallthrough(&mut [
            vec![BlockItem::Inst(
                MachInst::Jcc {
                    cc: CondCode::Ne,
                    target: 1,
                },
                Line::NONE,
            )],
            vec![mov()],
        ]);
        assert_eq!(counts, vec![0, 1]);
    }

    /// A trampoline label bound in the middle of a block names the instruction
    /// that follows it, exactly as a block label does.
    #[test]
    fn a_jump_to_a_trampoline_label_just_ahead_is_deleted() {
        let counts = fallthrough(&mut [vec![jmp(7), BlockItem::BindLabel(7), mov()]]);
        assert_eq!(counts, vec![1]);
    }

    /// Deleting one jump can leave the one in front of it jumping over nothing.
    /// The backward pass sees that in the same run.
    #[test]
    fn a_jump_made_redundant_by_a_deletion_is_deleted_too() {
        let counts = fallthrough(&mut [vec![jmp(1), jmp(1)], vec![mov()]]);
        assert_eq!(counts, vec![0, 1]);
    }

    /// The last block has nothing after it, so its jump names a point that is
    /// not the next instruction.
    #[test]
    fn a_jump_out_of_the_last_block_is_kept() {
        let counts = fallthrough(&mut [vec![mov()], vec![jmp(0)]]);
        assert_eq!(counts, vec![1, 1]);
    }
}
