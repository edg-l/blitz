use std::collections::BTreeMap;

use crate::egraph::extract::VReg;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::regalloc::Allocation;
use crate::x86::abi::{FP_RETURN_REG, GPR_RETURN_REG};
use crate::x86::inst::{LabelId, MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

use super::edge_copies::edge_copies;
use super::state::LowerCtx;
use super::{BlockItem, CompileError};

/// Emit a conditional jump, expanding OrdEq/UnordNe into multi-instruction sequences.
/// Returns the items and updates `next_label` if an internal label was needed.
fn emit_jcc(cc: CondCode, target: LabelId, next_label: &mut LabelId) -> Vec<BlockItem> {
    match cc {
        CondCode::OrdEq => {
            // Jump to target if ZF=1 AND PF=0:
            //   jp skip; je target; skip:
            let skip = *next_label;
            *next_label += 1;
            vec![
                BlockItem::Inst(MachInst::Jcc {
                    cc: CondCode::Parity,
                    target: skip,
                }),
                BlockItem::Inst(MachInst::Jcc {
                    cc: CondCode::Eq,
                    target,
                }),
                BlockItem::BindLabel(skip),
            ]
        }
        CondCode::UnordNe => {
            // Jump to target if ZF=0 OR PF=1:
            //   jp target; jne target
            vec![
                BlockItem::Inst(MachInst::Jcc {
                    cc: CondCode::Parity,
                    target,
                }),
                BlockItem::Inst(MachInst::Jcc {
                    cc: CondCode::Ne,
                    target,
                }),
            ]
        }
        _ => vec![BlockItem::Inst(MachInst::Jcc { cc, target })],
    }
}

/// The register holding a `Ret`'s value, which is argument 0 of the schedule's
/// `Op::TerminatorArgs`: the VReg as splitting and coalescing left it.
fn ret_value_reg(args: &BTreeMap<u32, VReg>, regs: &Allocation) -> Option<Reg> {
    let vreg = regs.coalesce_aliases.resolve(*args.get(&0)?);
    regs.reg(vreg)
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
    let (func, egraph) = (ctx.st.func, ctx.st.egraph);
    match op {
        EffectfulOp::Ret { val } => {
            let mut items = Vec::new();
            // A constant return value in a function that makes calls is
            // materialized straight into the ABI register instead of being
            // trusted to a register assignment.
            //
            // The assignment cannot be trusted there: the class map may resolve
            // the constant to a VReg the allocator placed in RAX, and the code
            // below then emits nothing because the value looks like it is
            // already in place. For `return 0` after a call that is exactly
            // wrong -- RAX holds the callee's return value, so main returned
            // whatever printf did.
            //
            // Restricted to functions containing a call so call-free code keeps
            // the single `mov rax, K; ret` it already emits; with no call there
            // is nothing that could have clobbered RAX behind our back.
            let func_has_calls = func
                .blocks
                .iter()
                .any(|b| b.ops.iter().any(|o| matches!(o, EffectfulOp::Call { .. })));
            let const_ret = val
                .as_ref()
                .filter(|_| func_has_calls)
                .filter(|_| !func.return_types.first().is_some_and(|t| t.is_float()))
                .and_then(|&cid| egraph.get_constant(cid.class()));
            if let Some((value, ty)) = const_ret {
                items.push(BlockItem::Inst(MachInst::MovRI {
                    size: OpSize::from_int_type(&ty),
                    dst: Operand::Reg(GPR_RETURN_REG),
                    imm: value,
                }));
            } else if let Some(&ret_cid) = val.as_ref() {
                // Without a move the function would return whatever the ABI
                // register happened to hold, and nothing downstream could see it.
                let ret_reg = ret_value_reg(site.args, ctx.regs).ok_or_else(|| {
                    ctx.error(
                        "lowering",
                        format!(
                            "Ret: no register for value class {:?}; the terminator names {:?} \
                         and the CFG states {:?}",
                            egraph.unionfind.find_immutable(ret_cid.class()),
                            site.args.get(&0),
                            ret_cid.vreg(),
                        ),
                    )
                })?;
                let is_float_ret = func.return_types.first().is_some_and(|t| t.is_float());
                let abi_reg = if is_float_ret {
                    FP_RETURN_REG
                } else {
                    GPR_RETURN_REG
                };
                if ret_reg != abi_reg {
                    if is_float_ret {
                        items.push(BlockItem::Inst(MachInst::MovsdRR {
                            dst: Operand::Reg(abi_reg),
                            src: Operand::Reg(ret_reg),
                        }));
                    } else {
                        let ret_size = func
                            .return_types
                            .first()
                            .map(OpSize::from_int_type)
                            .unwrap_or(OpSize::S64);
                        items.push(BlockItem::Inst(MachInst::MovRR {
                            size: ret_size,
                            dst: Operand::Reg(abi_reg),
                            src: Operand::Reg(ret_reg),
                        }));
                    }
                }
            }
            // Ret marker: replaced with emit_epilogue() in the encoding loop.
            items.push(BlockItem::Inst(MachInst::Ret));
            Ok(items)
        }

        EffectfulOp::Jump { target, args } => {
            let mut items: Vec<BlockItem> = edge_copies(ctx, site, *target, args, 0)?
                .into_iter()
                .map(BlockItem::Inst)
                .collect();
            // Fallthrough optimization: omit the jump if the target is the
            // immediately following block in emission (RPO) order.
            if site.next_block != Some(*target) {
                items.push(BlockItem::Inst(MachInst::Jmp {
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
        } => {
            let side = |target, args, arg_base| -> Result<Side, CompileError> {
                Ok(Side {
                    target,
                    copies: edge_copies(ctx, site, target, args, arg_base)?,
                    is_next: site.next_block == Some(target),
                    depth: depth_of(ctx, site, target),
                })
            };
            let taken = side(*bb_true, true_args, 0)?;
            let other = side(*bb_false, false_args, true_args.len())?;
            Ok(lower_branch(*cc, taken, other, next_label, out_of_line))
        }

        EffectfulOp::Load { .. } | EffectfulOp::Store { .. } | EffectfulOp::Call { .. } => {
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
            .map(BlockItem::Inst)
    }

    /// The copies, and a jump to the target unless it comes next.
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
    let fresh_label = |next_label: &mut LabelId| {
        let label = *next_label;
        *next_label += 1;
        label
    };
    let falls_into = |side: &Side, away: &Side| {
        side.copies.is_empty() && side.is_next && side.depth > away.depth
    };
    if taken.copies.is_empty() && other.copies.is_empty() && taken.is_next {
        return emit_jcc(cc.negated(), other.label(), next_label);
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
        return emit_jcc(cc, stub, next_label);
    }
    if taken.copies.is_empty() {
        let mut items = emit_jcc(cc, taken.label(), next_label);
        items.extend(other.inline());
        return items;
    }
    if other.copies.is_empty() {
        let mut items = emit_jcc(cc.negated(), other.label(), next_label);
        items.extend(taken.inline());
        return items;
    }
    let l_other = fresh_label(next_label);
    let mut items = emit_jcc(cc.negated(), l_other, next_label);
    items.extend(taken.inline());
    items.push(BlockItem::BindLabel(l_other));
    items.extend(other.inline());
    items
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regalloc::Assignment;
    use crate::regalloc::coalesce::CoalesceAliases;

    /// The schedule's answer is the one coalescing renamed, so the lookup follows
    /// the alias to the VReg that has the register.
    #[test]
    fn ret_value_follows_the_coalesced_name() {
        let regs = Allocation {
            per_block_insts: vec![],
            assignment: BTreeMap::from([(VReg(3), Assignment::Reg(Reg::RDX))]),
            callee_saved_used: vec![],
            unprecolored_params: vec![],
            coalesce_aliases: CoalesceAliases::new(&[(3, 1)]),
        };
        let args = BTreeMap::from([(0, VReg(1))]);
        assert_eq!(ret_value_reg(&args, &regs), Some(Reg::RDX));
        assert_eq!(ret_value_reg(&BTreeMap::new(), &regs), None);
    }
}
