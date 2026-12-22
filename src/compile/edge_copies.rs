//! The copies a jump makes into its target's block parameters.
//!
//! The copies of one edge happen at once: a source may be another's destination.
//! [`edge_copies`] decides what each parameter needs and [`emit`] orders them.

use std::collections::BTreeMap;

use crate::compile::cfg::resolve_block_param_vreg;
use crate::compile::program_point::ProgramPoint;
use crate::egraph::extract::VReg;
use crate::emit::phi_elim::phi_copies;
use crate::ir::effectful::{BlockId, TermArg, TermArgs};
use crate::ir::function::BasicBlock;
use crate::ir::op::ClassId;
use crate::regalloc::Assignment;
use crate::regalloc::slots::CELL_BYTES;
use crate::x86::abi::SCRATCH_GPR;
use crate::x86::addr::Addr;
use crate::x86::inst::{MachInst, OpSize, Operand};
use crate::x86::reg::{Reg, RegClass};

use super::CompileError;
use super::lower::slot_store;
use super::state::LowerCtx;
use super::terminator::TerminatorSite;

/// One parameter's copy.
#[derive(Debug, Clone)]
enum EdgeCopy {
    /// Register to register, `src -> dst`.
    Reg(Reg, Reg, OpSize),
    /// Register to frame slot.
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

/// Returns the instructions a jump to `target` with `args` runs first.
///
/// `arg_base` is where this edge's arguments start among the terminator's: 0, or
/// the true edge's argument count for a branch's false edge.
pub(super) fn edge_copies(
    ctx: &LowerCtx,
    site: &TerminatorSite,
    target: BlockId,
    args: &TermArgs,
    arg_base: usize,
) -> Result<Vec<MachInst>, CompileError> {
    // The VReg beside each argument's class is what linearization chose; the
    // authority at this point is `site.args`, which the splitter rewrote and
    // coalescing renamed. The class is read for one question a VReg cannot
    // answer: whether an argument *is* the parameter it feeds.
    let args = args.as_committed().ok_or_else(|| {
        let message = format!(
            "block {}: terminator arguments were never committed",
            site.block_idx
        );
        ctx.error("phi-elim", message)
    })?;
    if args.is_empty() {
        return Ok(vec![]);
    }
    let blocks = &ctx.st.func.blocks;
    let target_idx = blocks
        .iter()
        .position(|b| b.id == target)
        .ok_or_else(|| ctx.error("phi-elim", format!("jump target block {target} not found")))?;
    let edge = Edge {
        ctx,
        site,
        target: &blocks[target_idx],
        target_idx,
    };
    let mut copies = Vec::new();
    // Two parameters of one block can be the same e-class, and then they are one
    // value in one register: `phi_removal` unions a parameter's class with the
    // one its predecessors pass. The second copy would write the value its
    // destination already holds, and a parallel copy cannot express two writes
    // to one register.
    let mut copied: BTreeMap<ClassId, usize> = BTreeMap::new();
    for (param_idx, arg) in args.iter().enumerate() {
        let param = edge.param_class(param_idx)?;
        if let Some(first) = copied.get(&param) {
            edge.trace(param_idx, || {
                format!("param {param:?} is also p{first}: one value, one copy")
            });
            continue;
        }
        if let Some(copy) = edge.copy(param_idx, param, arg, arg_base + param_idx)? {
            copies.push(copy);
            copied.insert(param, param_idx);
        }
    }
    Ok(emit(ctx, &copies))
}

/// One edge out of the block at `site`.
struct Edge<'a> {
    ctx: &'a LowerCtx<'a>,
    site: &'a TerminatorSite<'a>,
    target: &'a BasicBlock,
    target_idx: usize,
}

impl Edge<'_> {
    fn error(&self, param_idx: usize, what: &str) -> CompileError {
        let message = format!(
            "b{} -> b{} p{param_idx}: {what}",
            self.site.block_idx, self.target.id
        );
        self.ctx.error("phi-elim", message)
    }

    fn trace(&self, param_idx: usize, what: impl FnOnce() -> String) {
        let name = &self.ctx.st.func.name;
        if crate::trace::enabled_for("phi", name) {
            tracing::debug!(
                target: "blitz::phi",
                "[{name}] b{} -> {} p{param_idx}: {}",
                self.site.block_idx,
                self.target.id,
                what(),
            );
        }
    }

    fn param_class(&self, param_idx: usize) -> Result<ClassId, CompileError> {
        self.ctx
            .st
            .block_param_map
            .get(&(self.target.id, param_idx as u32))
            .map(|&class| self.ctx.st.egraph.unionfind.find_immutable(class))
            .ok_or_else(|| self.error(param_idx, "the parameter is not in block_param_map"))
    }

    /// Returns the copy that gives parameter `param_idx` its value, or `None`
    /// when it is already where the target reads it.
    fn copy(
        &self,
        param_idx: usize,
        param: ClassId,
        arg: &TermArg,
        arg_idx: usize,
    ) -> Result<Option<EdgeCopy>, CompileError> {
        let egraph = self.ctx.st.egraph;
        let arg_class = egraph.unionfind.find_immutable(arg.class);
        let Some((arg_vreg, src)) = self.source(param_idx, arg_class, arg_idx)? else {
            return Ok(None);
        };
        let param_vreg = self.param_vreg(param_idx);
        let copy = self.copy_from(param_idx, param, param_vreg, arg_class, src)?;
        self.trace(param_idx, || {
            // `k=<n>` is the argument class's constant value when it has one. Two
            // params with different `k` reading the same `src` is the signature
            // of an argument resolved to the wrong VReg.
            let constant = egraph
                .get_constant(arg_class)
                .map_or(String::new(), |(k, _)| format!(" k={k}"));
            let dst = match &copy {
                Some(EdgeCopy::Reg(_, dst, _)) => format!("dst={dst:?}"),
                Some(EdgeCopy::Slot { slot, .. } | EdgeCopy::SlotToSlot { dst_slot: slot, .. }) => {
                    format!("slot {slot}")
                }
                None => "(skipped: already there)".into(),
            };
            format!(
                "arg {arg_class:?}{constant} {arg_vreg:?} src={src:?} -> \
                 param {param:?} {param_vreg:?} {dst}"
            )
        });
        Ok(copy)
    }

    /// Returns the VReg holding argument `arg_idx` and where the allocator put
    /// it, or `None` when the splitter already stored it to the parameter's slot.
    fn source(
        &self,
        param_idx: usize,
        arg_class: ClassId,
        arg_idx: usize,
    ) -> Result<Option<(VReg, Assignment)>, CompileError> {
        // The operand the schedule carries is the one the splitter rewrote and
        // coalescing renamed, so it names the VReg that holds the value at this
        // point. The class map does not follow those rewrites.
        let Some(&vreg) = self.site.args.get(&(arg_idx as u32)) else {
            // The slot store the splitter placed in this block wrote it, which is
            // only true when the parameter reads that slot. Otherwise nothing on
            // this edge writes the parameter.
            let routed = (self.target.id, param_idx as u32);
            return if self.ctx.st.slot_params.contains_key(&routed) {
                Ok(None)
            } else {
                let what = "the argument has no operand and the parameter is not slot-routed, \
                            so nothing writes the parameter";
                Err(self.error(param_idx, what))
            };
        };
        let regs = self.ctx.regs;
        let vreg = regs.coalesce_aliases.resolve(vreg);
        let place = regs.assignment.get(&vreg).copied().ok_or_else(|| {
            let what = format!(
                "argument {vreg:?} (class {arg_class:?}) has neither a register nor a slot, \
                 so the copy has no source"
            );
            self.error(param_idx, &what)
        })?;
        Ok(Some((vreg, place)))
    }

    /// Returns the VReg the copy writes. Every pass touching one of these copies
    /// resolves it through `cfg::resolve_block_param_vreg`, so none can disagree
    /// about which it is.
    fn param_vreg(&self, param_idx: usize) -> Option<VReg> {
        let (st, regs) = (self.ctx.st, self.ctx.regs);
        let vreg = resolve_block_param_vreg(
            self.target,
            param_idx as u32,
            self.target_idx,
            &regs.per_block_insts[self.target_idx],
            st.egraph,
            &st.class_to_vreg,
            st.block_param_map,
        )?;
        Some(regs.coalesce_aliases.resolve(vreg))
    }

    /// Returns the frame slot parameter `param_idx` lives in, if it is in one.
    fn param_slot(&self, param_idx: usize, place: Option<Assignment>) -> Option<ParamSlot> {
        let routed = (self.target.id, param_idx as u32);
        match self.ctx.st.slot_params.get(&routed) {
            Some(info) => Some(ParamSlot::Routed {
                slot: info.slot,
                value_alias: info.value_alias,
            }),
            None => Some(ParamSlot::Allocated {
                slot: i64::from(place?.slot()?),
            }),
        }
    }

    fn copy_from(
        &self,
        param_idx: usize,
        param: ClassId,
        param_vreg: Option<VReg>,
        arg_class: ClassId,
        src: Assignment,
    ) -> Result<Option<EdgeCopy>, CompileError> {
        let place = param_vreg.and_then(|v| self.ctx.regs.assignment.get(&v).copied());
        if let Some(param_slot) = self.param_slot(param_idx, place) {
            let (slot, store) = match param_slot {
                // The splitter leaves the value where it already is, so on the
                // edge that carries it unchanged the parameter's slot *is* the
                // argument's storage, and storing from a register that has since
                // been reused would clobber it. Class identity names that edge.
                // The exception is a parameter that carries the expression the
                // argument names rather than storage of its own: its feeding edge
                // is the one that must store.
                ParamSlot::Routed { slot, value_alias } => {
                    (slot, arg_class != param || value_alias)
                }
                // A slot of the parameter's own, so the same class on both ends
                // says nothing about where the value is.
                ParamSlot::Allocated { slot } => (slot, src != Assignment::Slot(slot as u32)),
            };
            return Ok(store.then_some(match src {
                Assignment::Reg(src_reg) => EdgeCopy::Slot { src_reg, slot },
                Assignment::Slot(src_slot) => EdgeCopy::SlotToSlot {
                    src_slot: i64::from(src_slot),
                    dst_slot: slot,
                },
            }));
        }
        let Some(param_vreg) = param_vreg else {
            return Err(self.unmapped_param(param_idx, param));
        };
        let Some(dst) = place.and_then(Assignment::reg) else {
            // The parameter carries the expression the argument already names. The
            // target block computes that class itself, as it does a constant, so
            // there is nothing to copy and nowhere to copy it to.
            if arg_class == param {
                return Ok(None);
            }
            // Writing nothing would leave the block reading whatever the register
            // last held, and on a back edge that is a loop that does not end.
            let what = format!(
                "parameter {param_vreg:?} (class {param:?}) has neither a register nor a slot, \
                 and its class is not the argument's ({arg_class:?}), so the copy has no \
                 destination"
            );
            return Err(self.error(param_idx, &what));
        };
        // A parallel copy into registers is resolved as a permutation, which a
        // memory source cannot join: reading it takes a register, and which one is
        // free depends on where in the permutation the read lands. No allocator
        // produces this pair, since one that keeps values in slots keeps
        // parameters there too.
        let Assignment::Reg(src) = src else {
            let what = format!(
                "the argument is in {src:?} but the parameter is in {dst:?}, \
                 and a permutation cannot read memory"
            );
            return Err(self.error(param_idx, &what));
        };
        // A general-purpose copy is the parameter's width. An XMM one is the whole
        // register whatever the type (`phi_elim::copy_step_insts`), so its size is
        // never read.
        let ty = &self.target.param_types[param_idx];
        let size = match ty.reg_class() {
            RegClass::XMM => OpSize::S64,
            _ => OpSize::from_int_type(ty),
        };
        Ok(Some(EdgeCopy::Reg(src, dst, size)))
    }

    fn unmapped_param(&self, param_idx: usize, param: ClassId) -> CompileError {
        let segments: Vec<String> = self
            .ctx
            .st
            .class_to_vreg
            .iter_segments()
            .filter(|&(class, ..)| class == param)
            .map(|(_, v, start, end)| format!("{v:?} {start:?}..={end:?}"))
            .collect();
        let what = format!(
            "parameter class {param:?} has no VReg at {:?}; segments for the class: [{}]",
            ProgramPoint::block_entry(self.target_idx),
            segments.join(", ")
        );
        self.error(param_idx, &what)
    }
}

/// Orders the copies of one edge.
///
/// Everything that writes memory goes first: stores out of a register, then
/// copies from one slot to another. The register copies follow as a permutation.
/// That is safe because a memory write is never a register copy's destination,
/// so the two commute. `SCRATCH_GPR` carries the memory-to-memory copies and is
/// the permutation's scratch, which no value occupies at either point.
fn emit(ctx: &LowerCtx, copies: &[EdgeCopy]) -> Vec<MachInst> {
    let (frame, slots) = (ctx.frame, &ctx.st.slots);
    let mut stores = Vec::new();
    let mut between_slots = Vec::new();
    let mut registers = Vec::new();
    for copy in copies {
        match *copy {
            EdgeCopy::Slot { src_reg, slot } => {
                stores.push(slot_store(frame, slots, slot as u32, src_reg));
            }
            EdgeCopy::SlotToSlot { src_slot, dst_slot } => {
                between_slots.push((src_slot, dst_slot));
            }
            EdgeCopy::Reg(src, dst, size) => registers.push((src, dst, size)),
        }
    }

    // Eight raw bytes at a time: a slot is eight bytes whatever it holds, so a
    // float needs no XMM scratch to travel through, and a sixteen-byte parameter
    // is two of them.
    //
    // Order does not matter, because the allocator lets no destination here be
    // another copy's source: an argument that *is* one of the target's parameters
    // is copied to a slot of its own before the terminator.
    let addr_of = |slot: i64| Addr {
        base: Some(frame.spill_base),
        index: None,
        scale: 1,
        disp: frame.spill_offset + (slot as i32) * 8,
    };
    let mut insts = stores;
    for (src_slot, dst_slot) in between_slots {
        let bytes = slots.bytes(src_slot as u32).unwrap_or(CELL_BYTES);
        for cell in 0..i64::from(bytes.div_ceil(CELL_BYTES)) {
            insts.push(MachInst::MovRM {
                size: OpSize::S64,
                dst: Operand::Reg(SCRATCH_GPR),
                addr: addr_of(src_slot + cell),
            });
            insts.push(MachInst::MovMR {
                size: OpSize::S64,
                addr: addr_of(dst_slot + cell),
                src: Operand::Reg(SCRATCH_GPR),
            });
        }
    }
    insts.extend(phi_copies(&registers, SCRATCH_GPR));
    insts
}
