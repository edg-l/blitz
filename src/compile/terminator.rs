use std::collections::BTreeMap;

use crate::compile::program_point::ProgramPoint;
use crate::egraph::extract::VReg;
use crate::emit::phi_elim::phi_copies;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::ClassId;
use crate::regalloc::coalesce::chase_alias;
use crate::regalloc::slots::CELL_BYTES;
use crate::regalloc::{Allocation, Assignment, SlotAllocator};
use crate::x86::abi::{FP_RETURN_REG, FrameLayout, GPR_RETURN_REG, SCRATCH_GPR};
use crate::x86::addr::Addr;
use crate::x86::encode::inst_size;
use crate::x86::inst::{LabelId, MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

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

/// Rewrite branch targets to skip through empty trampoline blocks.
///
/// A block is "empty" if its items contain only a single `Jmp { target }` (no phi
/// copies, no labels). For any such block, we record `block_id -> target` and then
/// rewrite all `Jcc` and `Jmp` instructions that point to it to jump directly to
/// the final destination. Repeated until no changes occur (handles chains).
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
                    if let BlockItem::Inst(inst) = item {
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

        // Rewrite Jcc/Jmp targets in all blocks. A rewrite that lands on the
        // target the jump already had is not a change: a cycle of trampolines
        // redirects onto itself, and counting that as progress means the outer
        // loop rebuilds the same map forever.
        let mut changed = false;
        for items in block_items.iter_mut() {
            for item in items.iter_mut() {
                if let BlockItem::Inst(MachInst::Jmp { target } | MachInst::Jcc { target, .. }) =
                    item
                    && let Some(&new_target) = redirect.get(target)
                    && new_target != *target
                {
                    *target = new_target;
                    changed = true;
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
/// and callee-saved restores included.
pub(super) fn duplicate_return_tails(
    block_items: &mut [Vec<BlockItem>],
    func: &Function,
    layout_order: &[usize],
    epilogue_size: usize,
) {
    let mut tails: BTreeMap<LabelId, Vec<MachInst>> = BTreeMap::new();
    for (items, &block) in block_items.iter().zip(layout_order) {
        let insts: Option<Vec<MachInst>> = items
            .iter()
            .map(|item| match item {
                BlockItem::Inst(MachInst::Jmp { .. } | MachInst::Jcc { .. }) => None,
                BlockItem::Inst(inst) => Some(inst.clone()),
                BlockItem::BindLabel(_) => None,
            })
            .collect();
        let Some(insts) = insts else { continue };
        let Some((MachInst::Ret, body)) = insts.split_last() else {
            continue;
        };
        let size = body.iter().map(inst_size).sum::<usize>() + epilogue_size;
        if size <= MAX_RETURN_TAIL_BYTES {
            tails.insert(func.blocks[block].id as LabelId, insts);
        }
    }
    for items in block_items {
        if let Some(BlockItem::Inst(MachInst::Jmp { target })) = items.last()
            && let Some(tail) = tails.get(target)
        {
            items.pop();
            items.extend(tail.iter().cloned().map(BlockItem::Inst));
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
            let BlockItem::Inst(MachInst::Jmp { target } | MachInst::Jcc { target, .. }) =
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
                BlockItem::Inst(_) => return Some(false),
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

/// A phi copy entry: either a register-to-register copy or a slot store.
///
/// Used internally in `lower_terminator` to handle slot-routed block-param
/// slot spilling: when a block param is slot-spilled, the predecessor emits
/// a `Slot` copy (stores the arg reg to the spill slot) instead of the
/// normal register-to-register phi copy.
#[derive(Debug, Clone)]
enum PhiCopy {
    /// Normal register copy: `src -> dst`.
    Reg(Reg, Reg, OpSize),
    /// Slot store: store `src_reg` to spill slot `slot`.
    Slot { src_reg: Reg, slot: i64 },
    /// Both ends are frame slots, so the copy goes through one register.
    ///
    /// An allocator that keeps every value in a slot places the arguments of a
    /// jump nowhere: a block with more parameters than the machine has registers
    /// would otherwise need all of them live at once, which is a shape no
    /// allocation can have.
    SlotToSlot { src_slot: i64, dst_slot: i64 },
}

/// Which pass put a block parameter in a frame slot, and where.
///
/// The two are not interchangeable: one leaves the value where it already is
/// and the other gives the parameter storage of its own, so what makes a copy
/// on an edge unnecessary is a different question for each.
#[derive(Clone, Copy)]
enum ParamSlot {
    /// The pressure splitter routed the parameter through a slot before the
    /// schedules were built. `value_alias` marks a parameter that names the
    /// value it carries rather than storage of its own.
    Routed { slot: i64, value_alias: bool },
    /// The allocator placed it, as it places every value it keeps in memory.
    Allocated { slot: i64 },
}

impl ParamSlot {
    fn slot(self) -> i64 {
        match self {
            ParamSlot::Routed { slot, .. } | ParamSlot::Allocated { slot } => slot,
        }
    }
}

/// The register holding a `Ret`'s value, which is argument 0 of the schedule's
/// `Op::TerminatorArgs`: the VReg as splitting and coalescing left it.
fn ret_value_reg(args: &BTreeMap<u32, VReg>, regs: &Allocation) -> Option<Reg> {
    let vreg = chase_alias(*args.get(&0)?, &regs.coalesce_aliases);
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
    let edge_moves = |target: BlockId, args: &TermArgs, arg_base: usize| {
        let copies = build_phi_copies(ctx, site, target, args, arg_base)?;
        Ok(emit_phi_copies(
            &copies,
            SCRATCH_GPR,
            ctx.frame,
            &ctx.st.slots,
        ))
    };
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
                // A returned value that resolves to no register used to emit no
                // move at all, so the function returned whatever the ABI register
                // happened to hold -- a wrong answer with nothing downstream able
                // to see it. There is no correct code to emit here, so say so.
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
            let mut items: Vec<BlockItem> = edge_moves(*target, args, 0)?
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
            let cc = *cc;

            let true_phi = edge_moves(*bb_true, true_args, 0)?;
            let false_phi = edge_moves(*bb_false, false_args, true_args.len())?;

            let false_is_fallthrough = site.next_block == Some(*bb_false);
            let true_is_fallthrough = site.next_block == Some(*bb_true);

            let mut items = Vec::new();
            // Which side the `jcc` names is forced by the copies: the side it
            // jumps to is reached without running any, so it has to be the side
            // that has none. When *neither* side has copies the choice is free,
            // and it goes to whichever leaves the following block as the
            // fallthrough -- a loop body laid after its header is reached by a
            // branch that is not taken, and a not-taken branch is nearly free
            // where a taken one costs the iteration a slot.
            //
            // A side that is the fallthrough, has no copies, and is deeper in
            // the loop nest than the other side keeps the not-taken path even
            // when the other side has copies: those go out of line, behind a
            // label the `jcc` names. Left inline they would sit between the
            // branch and the block laid out after it -- a loop body behind its
            // header's exit copies -- so every iteration would take a branch
            // over them, and a header ending in a `jmp` is one loop rotation
            // cannot copy. Depth is what says which side runs more: a latch's
            // fallthrough is the loop's exit, and its back edge, copies and
            // all, is the side to keep inline.
            let depth_of = |id: BlockId| {
                func.blocks
                    .iter()
                    .position(|b| b.id == id)
                    .map_or(0, |i| site.loop_depths[i])
            };
            let deeper = |a: BlockId, b: BlockId| depth_of(a) > depth_of(b);
            if true_phi.is_empty() && false_phi.is_empty() && true_is_fallthrough {
                // jcc !cc, false_block; fall through to true_block
                items.extend(emit_jcc(cc.negated(), *bb_false as LabelId, next_label));
            } else if true_phi.is_empty() && true_is_fallthrough && deeper(*bb_true, *bb_false) {
                // jcc !cc, stub; fall through to true_block
                // stub: [false_phi]; jmp false_block
                let stub = *next_label;
                *next_label += 1;
                items.extend(emit_jcc(cc.negated(), stub, next_label));
                out_of_line.push(BlockItem::BindLabel(stub));
                out_of_line.extend(false_phi.into_iter().map(BlockItem::Inst));
                out_of_line.push(BlockItem::Inst(MachInst::Jmp {
                    target: *bb_false as LabelId,
                }));
            } else if false_phi.is_empty()
                && false_is_fallthrough
                && !true_phi.is_empty()
                && deeper(*bb_false, *bb_true)
            {
                // jcc cc, stub; fall through to false_block
                // stub: [true_phi]; jmp true_block
                let stub = *next_label;
                *next_label += 1;
                items.extend(emit_jcc(cc, stub, next_label));
                out_of_line.push(BlockItem::BindLabel(stub));
                out_of_line.extend(true_phi.into_iter().map(BlockItem::Inst));
                out_of_line.push(BlockItem::Inst(MachInst::Jmp {
                    target: *bb_true as LabelId,
                }));
            } else if true_phi.is_empty() {
                // jcc cc, true_block; [false_phi]; jmp false_block
                items.extend(emit_jcc(cc, *bb_true as LabelId, next_label));
                items.extend(false_phi.into_iter().map(BlockItem::Inst));
                if !false_is_fallthrough {
                    items.push(BlockItem::Inst(MachInst::Jmp {
                        target: *bb_false as LabelId,
                    }));
                }
            } else if false_phi.is_empty() {
                // jcc !cc, false_block; [true_phi]; jmp true_block
                items.extend(emit_jcc(cc.negated(), *bb_false as LabelId, next_label));
                items.extend(true_phi.into_iter().map(BlockItem::Inst));
                if !true_is_fallthrough {
                    items.push(BlockItem::Inst(MachInst::Jmp {
                        target: *bb_true as LabelId,
                    }));
                }
            } else {
                // Both sides have copies. Use trampoline labels.
                let l_false = *next_label;
                *next_label += 1;

                items.extend(emit_jcc(cc.negated(), l_false, next_label));
                items.extend(true_phi.into_iter().map(BlockItem::Inst));
                if !true_is_fallthrough {
                    items.push(BlockItem::Inst(MachInst::Jmp {
                        target: *bb_true as LabelId,
                    }));
                }
                items.push(BlockItem::BindLabel(l_false));
                items.extend(false_phi.into_iter().map(BlockItem::Inst));
                if !false_is_fallthrough {
                    items.push(BlockItem::Inst(MachInst::Jmp {
                        target: *bb_false as LabelId,
                    }));
                }
            }
            Ok(items)
        }

        EffectfulOp::Load { .. } | EffectfulOp::Store { .. } | EffectfulOp::Call { .. } => {
            unreachable!("non-terminators handled by lower_effectful_op")
        }
    }
}

/// Build phi copy entries for a jump to `target` with `args`.
///
/// Returns a list of `PhiCopy` values: either register-to-register copies
/// (`Reg`) or slot stores (`Slot`) for slot-spilled block params.
///
/// For each param:
/// - If the param VReg has a register in `regalloc`, emit `PhiCopy::Reg`.
/// - If the param VReg has NO register BUT `slot_spilled_params` has an entry
///   for `(target, param_idx)`, emit `PhiCopy::Slot` (store arg reg to slot).
/// - Otherwise skip (legacy: "flow through cross-block spill slots" path).
///
/// `arg_base` is where this edge's arguments start among the terminator's: 0, or
/// the true edge's argument count for a branch's false edge.
fn build_phi_copies(
    ctx: &LowerCtx,
    site: &TerminatorSite,
    target: BlockId,
    args: &TermArgs,
    arg_base: usize,
) -> Result<Vec<PhiCopy>, CompileError> {
    let st = ctx.st;
    let (func, egraph) = (st.func, st.egraph);
    let coalesce_aliases = &ctx.regs.coalesce_aliases;
    let src_block_idx = site.block_idx;
    // The VReg beside each argument's class is what linearization chose; the
    // authority at this point is `term_args`, which the splitter rewrote and
    // coalescing renamed. The class is read for one question a VReg cannot
    // answer: whether an argument *is* the parameter it feeds.
    let args = args.as_committed().ok_or_else(|| {
        ctx.error(
            "phi-elim",
            format!("block {src_block_idx}: terminator arguments were never committed"),
        )
    })?;
    if args.is_empty() {
        return Ok(vec![]);
    }
    let (target_block_idx, target_block) = func
        .blocks
        .iter()
        .enumerate()
        .find(|(_, b)| b.id == target)
        .ok_or_else(|| ctx.error("phi-elim", format!("jump target block {target} not found")))?;
    let n_params = target_block.param_types.len();
    if n_params == 0 {
        return Ok(vec![]);
    }

    let tgt_entry = ProgramPoint::block_entry(target_block_idx);
    let target_schedule = &ctx.regs.per_block_insts[target_block_idx];

    let trace = crate::trace::enabled_for("phi", &func.name);

    let mut copies = Vec::new();
    // Two parameters of one block can be the same e-class, and then they are one
    // value in one register: `phi_removal` unions a parameter's class with the
    // one its predecessors pass, so two parameters fed from one source collapse
    // onto the same class. The second copy would write the value its destination
    // already holds, and a parallel copy cannot express two writes to one
    // register.
    let mut params_copied: BTreeMap<ClassId, usize> = BTreeMap::new();
    for (param_idx, arg) in args.iter().enumerate() {
        let param_cid = st
            .block_param_map
            .get(&(target, param_idx as u32))
            .copied()
            .ok_or_else(|| {
                ctx.error(
                    "phi-elim",
                    format!("block param ({target}, {param_idx}) not found in block_param_map"),
                )
            })?;
        let canon_param = egraph.unionfind.find_immutable(param_cid);
        if let Some(&first_idx) = params_copied.get(&canon_param) {
            if trace {
                tracing::debug!(
                    target: "blitz::phi",
                    "[{}] b{src_block_idx} -> {target} p{param_idx}: param {canon_param:?} \
                     is also p{first_idx} -- one value, one copy, SKIPPED",
                    func.name,
                );
            }
            continue;
        }

        let canon_arg = egraph.unionfind.find_immutable(arg.class);
        // The operand the schedule carries is the answer, not a hint. It is the
        // one the splitter rewrote and coalescing renamed, so it names the VReg
        // that actually holds the value at this point; re-resolving the class
        // through a map those passes mutated is what produced the wrong answers
        // this op exists to stop.
        //
        // No operand means the argument travels through a stack slot, and the
        // slot store the splitter placed in this block already wrote it -- which
        // is only true when the parameter reads that slot rather than a
        // register. Where it does not, nothing on this edge writes the
        // parameter at all: the copy is not emitted here and no store stands in
        // for it, so the block reads whatever its register last held.
        let Some(&arg_vreg) = site.args.get(&((arg_base + param_idx) as u32)) else {
            if !st.slot_params.contains_key(&(target, param_idx as u32)) {
                return Err(ctx.error(
                    "phi-elim",
                    format!(
                        "block {src_block_idx} -> {target} p{param_idx}: argument has no \
                         operand, so nothing writes the parameter on this edge, and the \
                         parameter is not slot-routed either (param class {param_cid:?})"
                    ),
                ));
            }
            continue;
        };
        // Chase the alias chain, exactly as the destination side below does.
        // Without this the register lookup misses and the copy is silently
        // dropped -- which is a dropped back edge, so the loop never terminates.
        let arg_vreg = chase_alias(arg_vreg, coalesce_aliases);
        // `k=<n>` is the argument class's constant value when it has one. Two
        // params with different `k` reading the same `src` is the signature of
        // an argument resolved to the wrong VReg.
        let arg_const = match egraph.get_constant(canon_arg) {
            Some((v, _)) => format!(" k={v}"),
            None => String::new(),
        };
        let src = match ctx.regs.assignment.get(&arg_vreg).copied() {
            Some(a) => a,
            None => {
                // The argument side has no equivalent of the destination's
                // "it is the parameter's own class" case: whatever the classes
                // are, a copy needs a source to read. An argument the allocator
                // placed nowhere means the copy would read a register nothing
                // wrote, and on a back edge a dropped copy is a loop that does
                // not terminate.
                //
                // The comment this replaces claimed XMM values flowing through
                // cross-block spill slots reach here. Nothing does: with this as
                // a hard error, lit, the differential harness, the saved corpus
                // and 600 generated programs are all green.
                return Err(ctx.error(
                    "phi-elim",
                    format!(
                        "b{src_block_idx} -> {target} p{param_idx}: argument \
                         {arg_vreg:?} (class {canon_arg:?}{arg_const}) has neither a \
                         register nor a slot, so the phi copy has no source"
                    ),
                ));
            }
        };

        // A GPR copy is the parameter's width. An XMM one is the whole register
        // whatever the type, `V128` included (`phi_elim::copy_step_insts`), so
        // its size is never read.
        let param_ty = &target_block.param_types[param_idx];
        let size = if param_ty.reg_class() == crate::x86::RegClass::XMM {
            OpSize::S64
        } else {
            OpSize::from_int_type(param_ty)
        };

        // The destination, from the three places that can name it -- see
        // `cfg::resolve_block_param_vreg`, which every pass touching a phi copy
        // resolves through so they cannot disagree about which VReg the copy
        // writes. That includes the copy into a *slot*: reading the block's own
        // `param_vregs` there instead was a second derivation of the same fact,
        // and where the two disagreed the copy filled one slot while the block
        // read the other.
        //
        // No VReg is not yet an error: the splitter's routing below answers
        // without one.
        let param_vreg = super::cfg::resolve_block_param_vreg(
            target_block,
            param_idx as u32,
            target_block_idx,
            target_schedule,
            egraph,
            &st.class_to_vreg,
            st.block_param_map,
        )
        // Apply coalesce aliases so a dest VReg coalescing merged away resolves
        // to its canonical. Without this, the assignment lookup fails and the copy
        // is silently dropped, dropping the back-edge and miscompiling loops.
        // The source side chases the same chain above.
        .map(|v| chase_alias(v, coalesce_aliases));
        let param_assignment = param_vreg.and_then(|v| ctx.regs.assignment.get(&v).copied());

        // Two things put a parameter in a slot and they answer differently the
        // question of whether this edge has to write it.
        //
        // The splitter routes a parameter around pressure before the schedules
        // are built. It leaves the value where it already is, so the parameter's
        // slot *is* the argument's storage on the edge that carries it
        // unchanged, and re-storing from a register that no longer holds it
        // would clobber it. Class identity is what names that edge, and
        // `value_alias` names the one exception: a parameter that carries the
        // expression the argument names rather than storage of its own, whose
        // feeding edge is the one that must store.
        //
        // An allocator that keeps every value in a slot gives the parameter a
        // slot of its own, one the argument does not share, so the same class on
        // both ends says nothing about where the value is. A copy is needed
        // unless the argument is already in that very slot, which is a copy from
        // a slot to itself.
        let param_slot = match st.slot_params.get(&(target, param_idx as u32)) {
            Some(i) => Some(ParamSlot::Routed {
                slot: i.slot,
                value_alias: i.value_alias,
            }),
            None => param_assignment
                .and_then(crate::regalloc::Assignment::slot)
                .map(|slot| ParamSlot::Allocated { slot: slot as i64 }),
        };
        if let Some(param_slot) = param_slot {
            let slot = param_slot.slot();
            let store = match param_slot {
                ParamSlot::Routed { value_alias, .. } => canon_arg != canon_param || value_alias,
                ParamSlot::Allocated { .. } => src != Assignment::Slot(slot as u32),
            };
            if trace {
                tracing::debug!(
                    target: "blitz::phi",
                    "[{}] b{src_block_idx} -> {target} p{param_idx}: arg {canon_arg:?}{arg_const} \
                     {arg_vreg:?} src={src:?} -> param {param_vreg:?} slot {} {}",
                    func.name,
                    slot,
                    if store { "" } else { "(skipped: already there)" },
                );
            }
            if store {
                copies.push(match src {
                    Assignment::Reg(src_reg) => PhiCopy::Slot { src_reg, slot },
                    Assignment::Slot(src_slot) => PhiCopy::SlotToSlot {
                        src_slot: src_slot as i64,
                        dst_slot: slot,
                    },
                });
                params_copied.insert(canon_param, param_idx);
            }
            continue;
        }

        let param_vreg = param_vreg.ok_or_else(|| {
            ctx.error(
                "phi-elim",
                format!(
                    "param class {param_cid:?} of ({target}, {param_idx}) not in \
                     class_to_vreg at {tgt_entry:?}, jumping from block \
                     {src_block_idx}; segments for the class: [{}]",
                    st.class_to_vreg
                        .iter_segments()
                        .filter(|&(c, _, _, _)| c == param_cid)
                        .map(|(_, v, s, e)| format!("{v:?} {s:?}..={e:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })?;
        match param_assignment.and_then(crate::regalloc::Assignment::reg) {
            Some(dst_reg) => {
                if trace {
                    tracing::debug!(
                        target: "blitz::phi",
                        "[{}] b{src_block_idx} -> {target} p{param_idx}: arg {canon_arg:?}{arg_const} \
                         {arg_vreg:?} src={src:?} -> param {param_cid:?} {param_vreg:?} dst={dst_reg:?}",
                        func.name,
                    );
                }
                // A parallel copy into registers is resolved as a permutation,
                // which a memory source cannot join: reading it takes a register,
                // and which one is free depends on where in the permutation the
                // read lands. No allocator produces this pair -- one that keeps
                // values in slots keeps parameters there too.
                let Assignment::Reg(src_reg) = src else {
                    return Err(ctx.error(
                        "phi-elim",
                        format!(
                            "b{src_block_idx} -> {target} p{param_idx}: argument \
                             {arg_vreg:?} is in a slot but the parameter is in \
                             {dst_reg:?}, and a permutation cannot read memory"
                        ),
                    ));
                };
                copies.push(PhiCopy::Reg(src_reg, dst_reg, size));
                params_copied.insert(canon_param, param_idx);
            }
            None if canon_arg == canon_param => {
                // The parameter and the argument are one e-class, so the
                // parameter carries the expression the argument already names
                // rather than storage of its own. The target block resolves that
                // class itself -- a constant is re-emitted in every block that
                // needs it, which is why this one never got a register -- so
                // there is nothing to copy and nowhere to copy it to.
                //
                // This is the same identity the slot-routed path tests above,
                // and it is the whole of what the old blanket "no register, skip
                // it" covered: measured over lit, the differential harness, the
                // saved corpus and 180 generated programs, every parameter that
                // reached here had its argument's class. `pressure-seed128.c`
                // (b9 -> 130 p0, class 673) and `pressure-seed35.c`
                // (b69 -> 149 p0, class 1111) are the two that do.
                if trace {
                    tracing::debug!(
                        target: "blitz::phi",
                        "[{}] b{src_block_idx} -> {target} p{param_idx}: arg {canon_arg:?}{arg_const} \
                         {arg_vreg:?} src={src:?} -> param {param_cid:?} {param_vreg:?} \
                         is the argument's own class -- no copy needed",
                        func.name,
                    );
                }
            }
            None => {
                // A parameter of a class the argument does not name, placed
                // nowhere: no register, and no slot, since a slot-routed
                // parameter took the branch above. Writing nothing to it leaves
                // the block reading whatever the register last held, and on a
                // back edge that is a loop that does not terminate.
                return Err(ctx.error(
                    "phi-elim",
                    format!(
                        "b{src_block_idx} -> {target} p{param_idx}: parameter \
                         {param_vreg:?} (class {param_cid:?}) has neither a register \
                         nor a slot, and its class is not the argument's \
                         ({canon_arg:?}), so the phi copy has no destination"
                    ),
                ));
            }
        }
    }
    Ok(copies)
}

/// Emit `MachInst`s for a list of `PhiCopy` entries.
///
/// Everything that writes memory is emitted first -- stores out of a register
/// and copies from one slot to another -- and the register copies then go to
/// `phi_copies` for Briggs-style permutation resolution. That ordering is safe
/// because a memory write is never a phi-copy destination register, so the two
/// commute; `temp` carries the memory-to-memory copies and is the permutation's
/// scratch, which no value occupies at either point.
fn emit_phi_copies(
    copies: &[PhiCopy],
    temp: Reg,
    frame_layout: &FrameLayout,
    slots: &SlotAllocator,
) -> Vec<MachInst> {
    let mut result = Vec::new();
    let addr_of = |slot: i64| Addr {
        base: Some(frame_layout.spill_base),
        index: None,
        scale: 1,
        disp: frame_layout.spill_offset + (slot as i32) * 8,
    };

    // Emit slot stores first. Sized by `slot_store` from what the slot holds,
    // the same as every other write to a frame slot.
    for copy in copies {
        if let PhiCopy::Slot { src_reg, slot } = copy {
            result.push(super::lower::slot_store(
                frame_layout,
                slots,
                *slot as u32,
                *src_reg,
            ));
        }
    }

    // Memory-to-memory copies, eight raw bytes at a time: a slot is eight bytes
    // whatever it holds, so a float needs no XMM scratch to travel through.
    //
    // Order does not matter, and that is the allocator's doing rather than
    // luck. No destination here is another copy's source: an argument that
    // *is* one of the target's parameters is copied to a slot of its own
    // before the terminator, so the rotation a back edge can name cannot reach
    // this list.
    for copy in copies {
        if let PhiCopy::SlotToSlot { src_slot, dst_slot } = copy {
            // One cell at a time, however many the slot spans: a sixteen-byte
            // parameter is two, and the scratch is a GPR, which no single move
            // can fill with more than eight bytes.
            let cells = slots
                .bytes(*src_slot as u32)
                .unwrap_or(CELL_BYTES)
                .div_ceil(CELL_BYTES) as i64;
            for cell in 0..cells {
                result.push(MachInst::MovRM {
                    size: OpSize::S64,
                    dst: Operand::Reg(temp),
                    addr: addr_of(*src_slot + cell),
                });
                result.push(MachInst::MovMR {
                    size: OpSize::S64,
                    addr: addr_of(*dst_slot + cell),
                    src: Operand::Reg(temp),
                });
            }
        }
    }

    // Collect register copies and run through phi_copies for permutation.
    let reg_copies: Vec<(Reg, Reg, OpSize)> = copies
        .iter()
        .filter_map(|c| {
            if let PhiCopy::Reg(src, dst, size) = c {
                Some((*src, *dst, *size))
            } else {
                None
            }
        })
        .collect();

    result.extend(phi_copies(&reg_copies, temp));
    result
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::function::BasicBlock;

    /// Blocks 0..n with ids equal to indices, which is what lets `layout_order` be
    /// the identity below and a `LabelId` be a block index.
    fn func_of(n: usize) -> Function {
        Function {
            name: "f".to_string(),
            param_types: vec![],
            return_types: vec![],
            next_block_id: n as BlockId,
            blocks: (0..n)
                .map(|i| BasicBlock {
                    id: i as BlockId,
                    param_types: vec![],
                    param_vregs: vec![],
                    ops: vec![EffectfulOp::Ret { val: None }],
                })
                .collect(),
            param_class_ids: vec![],
            egraph: None,
            stack_slots: vec![],
            noinline: false,
        }
    }

    fn jmp(target: LabelId) -> BlockItem {
        BlockItem::Inst(MachInst::Jmp { target })
    }

    fn mov() -> BlockItem {
        BlockItem::Inst(MachInst::MovRR {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RAX),
            src: Operand::Reg(Reg::RCX),
        })
    }

    /// The instruction count of each block after `duplicate_return_tails`.
    fn duplicated(mut items: Vec<Vec<BlockItem>>, epilogue_size: usize) -> Vec<usize> {
        let func = func_of(items.len());
        let layout: Vec<usize> = (0..items.len()).collect();
        duplicate_return_tails(&mut items, &func, &layout, epilogue_size);
        items.iter().map(Vec::len).collect()
    }

    fn jump_to_a_return() -> Vec<Vec<BlockItem>> {
        let ret = BlockItem::Inst(MachInst::Ret);
        vec![vec![mov(), jmp(1)], vec![mov(), ret]]
    }

    #[test]
    fn a_jump_to_a_short_return_becomes_the_return() {
        assert_eq!(duplicated(jump_to_a_return(), 1), [3, 2]);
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
        let ret = BlockItem::Inst(MachInst::Ret);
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
                    BlockItem::Inst(MachInst::Jmp { target }) => Some(*target),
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
            vec![BlockItem::Inst(MachInst::Jcc {
                cc: CondCode::Ne,
                target: 1,
            })],
            vec![jmp(2)],
            vec![mov()],
        ];
        let func = func_of(3);
        thread_branches(&mut items, &func, &[0, 1, 2]);
        assert!(matches!(
            items[0][0],
            BlockItem::Inst(MachInst::Jcc { target: 2, .. }),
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
                    .filter(|item| matches!(item, BlockItem::Inst(_)))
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
            vec![BlockItem::Inst(MachInst::Jcc {
                cc: CondCode::Ne,
                target: 1,
            })],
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

    /// The schedule's answer is the one coalescing renamed, so the lookup follows
    /// the alias to the VReg that has the register.
    #[test]
    fn ret_value_follows_the_coalesced_name() {
        let regs = Allocation {
            per_block_insts: vec![],
            assignment: BTreeMap::from([(VReg(3), Assignment::Reg(Reg::RDX))]),
            callee_saved_used: vec![],
            unprecolored_params: vec![],
            coalesce_aliases: BTreeMap::from([(VReg(1), VReg(3))]),
        };
        let args = BTreeMap::from([(0, VReg(1))]);
        assert_eq!(ret_value_reg(&args, &regs), Some(Reg::RDX));
        assert_eq!(ret_value_reg(&BTreeMap::new(), &regs), None);
    }
}
