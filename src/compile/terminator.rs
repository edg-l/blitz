use std::collections::BTreeMap;

use crate::egraph::extract::VReg;
use crate::emit::phi_elim::copy_step_insts;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp};
use crate::ir::source::Line;
use crate::x86::abi::{SCRATCH_GPR, return_regs, sequentialize_copies};
use crate::x86::inst::{LabelId, MachInst, OpSize, Operand};

use super::edge_copies::edge_copies;
use super::state::LowerCtx;
use super::{BlockItem, CompileError};

/// Emit a conditional jump, expanding OrdEq/UnordNe into multi-instruction sequences.
/// Returns the items and updates `next_label` if an internal label was needed.
fn emit_jcc(cc: CondCode, target: LabelId, next_label: &mut LabelId, line: Line) -> Vec<BlockItem> {
    match cc {
        CondCode::OrdEq => {
            // Jump to target if ZF=1 AND PF=0:
            //   jp skip; je target; skip:
            let skip = *next_label;
            *next_label += 1;
            vec![
                BlockItem::Inst(
                    MachInst::Jcc {
                        cc: CondCode::Parity,
                        target: skip,
                    },
                    line,
                ),
                BlockItem::Inst(
                    MachInst::Jcc {
                        cc: CondCode::Eq,
                        target,
                    },
                    line,
                ),
                BlockItem::BindLabel(skip),
            ]
        }
        CondCode::UnordNe => {
            // Jump to target if ZF=0 OR PF=1:
            //   jp target; jne target
            vec![
                BlockItem::Inst(
                    MachInst::Jcc {
                        cc: CondCode::Parity,
                        target,
                    },
                    line,
                ),
                BlockItem::Inst(
                    MachInst::Jcc {
                        cc: CondCode::Ne,
                        target,
                    },
                    line,
                ),
            ]
        }
        _ => vec![BlockItem::Inst(MachInst::Jcc { cc, target }, line)],
    }
}

/// The instructions that put the returned values in their ABI registers.
///
/// The copies are one parallel copy, since one value can be in the other's register. A
/// constant is loaded behind them and not copied, so that whatever put it in a register
/// can go when nothing else reads it.
fn return_value_moves(
    ctx: &LowerCtx,
    site: &TerminatorSite,
    values: &[EffOperand],
) -> Result<Vec<MachInst>, CompileError> {
    let (func, egraph) = (ctx.st.func, ctx.st.egraph);
    let mut copies = Vec::new();
    let mut constants = Vec::new();
    let homes = func
        .return_types
        .iter()
        .zip(return_regs(&func.return_types));
    for ((index, value), (ty, abi_reg)) in (0u32..).zip(values).zip(homes) {
        // The VReg as splitting and coalescing left it. Without a move the function would
        // return whatever the ABI register happened to hold.
        let vreg = site.args.get(&index);
        let src = vreg
            .and_then(|&v| ctx.regs.reg(ctx.regs.coalesce_aliases.resolve(v)))
            .ok_or_else(|| {
                ctx.error(
                    "lowering",
                    format!(
                        "Ret: no register for value class {:?}; the terminator names {vreg:?} and \
                         the CFG states {:?}",
                        egraph.unionfind.find_immutable(value.class()),
                        value.vreg(),
                    ),
                )
            })?;
        let constant = egraph.get_constant(value.class());
        if src == abi_reg {
            continue;
        }
        match constant.filter(|_| !ty.is_float()) {
            Some((imm, _)) => constants.push(MachInst::MovRI {
                size: OpSize::from_int_type(ty),
                dst: Operand::Reg(abi_reg),
                imm,
            }),
            None => copies.push((src, abi_reg)),
        }
    }
    // Two registers' worth of copies are 64 bits wide: a cycle's temporary holds either.
    let size = match &func.return_types[..] {
        [ty] if !ty.is_float() => OpSize::from_int_type(ty),
        _ => OpSize::S64,
    };
    let steps = sequentialize_copies(&copies, SCRATCH_GPR).into_iter();
    let moves = steps.flat_map(|step| copy_step_insts(step, size));
    Ok(moves.chain(constants).collect())
}

/// Where a terminator stands, and what the final schedule says it passes.
pub(super) struct TerminatorSite<'a> {
    pub block_idx: usize,
    /// The block emitted right after this one, which a jump can fall into.
    pub next_block: Option<BlockId>,
    /// The VReg each terminator argument is in, by argument index. An argument
    /// routed through a stack slot has none.
    pub args: &'a BTreeMap<u32, VReg>,
    /// [`super::cfg::block_loop_depths`], by block index.
    pub loop_depths: &'a [u32],
}

/// Lowers a terminator, with the copies its edges make into block parameters.
///
/// `out_of_line` collects code that belongs to this terminator but must not sit
/// in the block. The caller places it after the function's last block, so it is
/// reached only through its label.
pub(super) fn lower_terminator(
    ctx: &LowerCtx,
    op: &EffectfulOp,
    site: &TerminatorSite,
    next_label: &mut LabelId,
    out_of_line: &mut Vec<BlockItem>,
) -> Result<Vec<BlockItem>, CompileError> {
    let line = op.line();
    let item = |inst| BlockItem::Inst(inst, line);
    match op {
        EffectfulOp::Ret { vals, .. } => {
            let moves = return_value_moves(ctx, site, vals)?;
            let mut items: Vec<BlockItem> = moves.into_iter().map(item).collect();
            // Ret marker: `Body::encode` puts the frame teardown in front of it.
            items.push(item(MachInst::Ret));
            Ok(items)
        }

        EffectfulOp::Jump { target, args } => {
            let mut items: Vec<BlockItem> = edge_copies(ctx, site, *target, args, 0)?
                .into_iter()
                .map(item)
                .collect();
            // Fallthrough optimization: omit the jump if the target is the
            // immediately following block in emission (RPO) order.
            if site.next_block != Some(*target) {
                items.push(item(MachInst::Jmp {
                    target: *target as LabelId,
                }));
            }
            Ok(items)
        }

        EffectfulOp::Branch {
            cond: _,
            cc,
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => {
            let side = |target, args, arg_base| -> Result<Side, CompileError> {
                Ok(Side {
                    target,
                    line,
                    copies: edge_copies(ctx, site, target, args, arg_base)?,
                    is_next: site.next_block == Some(target),
                    depth: depth_of(ctx, site, target),
                })
            };
            let taken = side(*bb_true, true_args, 0)?;
            let other = side(*bb_false, false_args, true_args.len())?;
            Ok(lower_branch(*cc, taken, other, next_label, out_of_line))
        }

        EffectfulOp::Switch { index, targets, .. } => {
            let vreg = site.args.get(&0);
            let index = vreg
                .and_then(|&v| ctx.regs.reg(ctx.regs.coalesce_aliases.resolve(v)))
                .ok_or_else(|| {
                    let why = format!("Switch: no register for its index {index:?} in {vreg:?}");
                    ctx.error("lowering", why)
                })?;
            let func = ctx.st.func;
            let table = func.blocks[site.block_idx].id;
            let base = Operand::Reg(SCRATCH_GPR);
            let load_base = MachInst::LeaRipRelative {
                dst: base.clone(),
                symbol: MachInst::jump_table(&func.name, table),
            };
            let jump = MachInst::TableJmp {
                table,
                base,
                index: Operand::Reg(index),
                targets: targets.clone(),
            };
            Ok(vec![item(load_base), item(jump)])
        }

        EffectfulOp::Load { .. }
        | EffectfulOp::Store { .. }
        | EffectfulOp::Sync { .. }
        | EffectfulOp::Call { .. } => {
            unreachable!("non-terminators handled by lower_effectful_op")
        }
    }
}

/// Returns how many loops the block `id` is in.
fn depth_of(ctx: &LowerCtx, site: &TerminatorSite, id: BlockId) -> u32 {
    let mut blocks = ctx.st.func.blocks.iter();
    let idx = blocks.position(|b| b.id == id);
    idx.map_or(0, |i| site.loop_depths[i])
}

/// One way out of a branch.
struct Side {
    target: BlockId,
    /// The source line of the branch.
    line: Line,
    copies: Vec<MachInst>,
    /// Whether the target is laid out right after the branching block.
    is_next: bool,
    depth: u32,
}

impl Side {
    fn label(&self) -> LabelId {
        self.target as LabelId
    }

    /// The copies, and a jump to the target.
    fn with_jump(&self) -> impl Iterator<Item = BlockItem> + '_ {
        let jump = MachInst::Jmp {
            target: self.label(),
        };
        self.copies
            .iter()
            .cloned()
            .chain([jump])
            .map(|inst| BlockItem::Inst(inst, self.line))
    }

    /// The copies, and a jump to the target unless it comes next. For code that ends the
    /// block.
    fn inline(&self) -> impl Iterator<Item = BlockItem> + '_ {
        let len = self.copies.len() + usize::from(!self.is_next);
        self.with_jump().take(len)
    }
}

/// Lays out a branch to `taken` when `cc` holds and to `other` when it does not.
///
/// Which side the `jcc` names is forced by the copies: the side it jumps to is
/// reached without running any, so it has to be the side that has none. When
/// *neither* side has copies the choice is free, and it goes to whichever leaves
/// the following block as the fallthrough: a loop body laid after its header is
/// reached by a branch that is not taken, and a not-taken branch is nearly free
/// where a taken one costs the iteration a slot.
///
/// A side that is the fallthrough, has no copies, and is deeper in the loop nest
/// than the other side keeps the not-taken path even when the other side has
/// copies: those go out of line, behind a label the `jcc` names. Left inline they
/// would sit between the branch and the block laid out after it, such as a loop
/// body behind its header's exit copies, so every iteration would take a branch
/// over them, and a header ending in a `jmp` is one loop rotation cannot copy.
/// Depth is what says which side runs more: a latch's fallthrough is the loop's
/// exit, and its back edge, copies and all, is the side to keep inline.
fn lower_branch(
    cc: CondCode,
    taken: Side,
    other: Side,
    next_label: &mut LabelId,
    out_of_line: &mut Vec<BlockItem>,
) -> Vec<BlockItem> {
    let line = taken.line;
    let fresh_label = |next_label: &mut LabelId| {
        let label = *next_label;
        *next_label += 1;
        label
    };
    let falls_into = |side: &Side, away: &Side| {
        side.copies.is_empty() && side.is_next && side.depth > away.depth
    };
    if taken.copies.is_empty() && other.copies.is_empty() && taken.is_next {
        return emit_jcc(cc.negated(), other.label(), next_label, line);
    }
    let out_of_line_side = if falls_into(&taken, &other) {
        Some((cc.negated(), &other))
    } else if falls_into(&other, &taken) && !taken.copies.is_empty() {
        Some((cc, &taken))
    } else {
        None
    };
    if let Some((cc, side)) = out_of_line_side {
        let stub = fresh_label(next_label);
        out_of_line.push(BlockItem::BindLabel(stub));
        out_of_line.extend(side.with_jump());
        return emit_jcc(cc, stub, next_label, line);
    }
    if taken.copies.is_empty() {
        let mut items = emit_jcc(cc, taken.label(), next_label, line);
        items.extend(other.inline());
        return items;
    }
    if other.copies.is_empty() {
        let mut items = emit_jcc(cc.negated(), other.label(), next_label, line);
        items.extend(taken.inline());
        return items;
    }
    // Only the side emitted last can fall into the block laid out next.
    let (cc, first, last) = if taken.is_next {
        (cc, &other, &taken)
    } else {
        (cc.negated(), &taken, &other)
    };
    let l_last = fresh_label(next_label);
    let mut items = emit_jcc(cc, l_last, next_label, line);
    items.extend(first.with_jump());
    items.push(BlockItem::BindLabel(l_last));
    items.extend(last.inline());
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::inst::{OpSize, Operand};
    use crate::x86::reg::Reg;

    fn copy(dst: Reg) -> MachInst {
        MachInst::MovRR {
            size: OpSize::S64,
            dst: Operand::Reg(dst),
            src: Operand::Reg(Reg::RAX),
        }
    }

    /// Where the branch ends up and the copies it makes on the way, with the block labelled
    /// `next` laid out after it.
    fn follow(items: &[BlockItem], taken: bool, next: LabelId) -> (LabelId, Vec<MachInst>) {
        let mut at = 0;
        let mut copies = Vec::new();
        while let Some(item) = items.get(at) {
            at += 1;
            let target = match item {
                BlockItem::Inst(MachInst::Jcc { cc, target }, _) => {
                    if (*cc == CondCode::Eq) != taken {
                        continue;
                    }
                    *target
                }
                BlockItem::Inst(MachInst::Jmp { target }, _) => *target,
                BlockItem::Inst(inst, _) => {
                    copies.push(inst.clone());
                    continue;
                }
                BlockItem::BindLabel(_) => continue,
            };
            let is_target = |i: &BlockItem| matches!(i, BlockItem::BindLabel(l) if *l == target);
            match items.iter().position(is_target) {
                Some(label) => at = label,
                None => return (target, copies),
            }
        }
        (next, copies)
    }

    /// Whichever way comes next, each goes to its own block through its own copies.
    #[test]
    fn both_ways_out_with_copies() {
        for next in [1, 2, 3] {
            let side = |target: BlockId, dst| Side {
                target,
                line: Line::NONE,
                copies: vec![copy(dst)],
                is_next: target as LabelId == next,
                depth: 0,
            };
            let (taken, other) = (side(1, Reg::RCX), side(2, Reg::RDX));
            let items = lower_branch(CondCode::Eq, taken, other, &mut 10, &mut Vec::new());
            assert_eq!(follow(&items, true, next), (1, vec![copy(Reg::RCX)]));
            assert_eq!(follow(&items, false, next), (2, vec![copy(Reg::RDX)]));
        }
    }
}
