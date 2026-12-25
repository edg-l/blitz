//! Lowers loads, stores and calls.

use crate::ir::call_conv::CallConv;
use std::slice;
use std::sync::Arc;

use crate::egraph::extract::VReg;
use crate::ir::Type;
use crate::ir::effectful::{Callee, EffOperand, EffectfulOp, FoldedBase, Symbol, SyncOp};
use crate::ir::machine_code::AsmOp;
use crate::ir::op::{Op, PureOp};
use crate::regalloc::interference::op_clobbers;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{
    ArgLoc, ArgSrc, CALLEE_GPR, CopyStep, SCRATCH_GPR, STACK_ALIGN, return_regs,
    sequentialize_copies, setup_call_args, stack_args_over_own,
};
use crate::x86::addr::Addr;
use crate::x86::inst::{AluOp, MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

use super::CompileError;
use super::barrier::{address_role_count, role_operand_count};
use super::lower::{load, spill_addr, store, user_slot_addr, value_move};
use super::state::LowerCtx;
use super::tail_call::TailCall;

/// `[reg]`.
fn at(reg: Reg) -> Addr {
    Addr {
        base: Some(reg),
        index: None,
        scale: 1,
        disp: 0,
    }
}

/// A position in a block's schedule.
#[derive(Clone, Copy)]
pub(super) struct SchedulePos {
    pub block_idx: usize,
    pub pos: usize,
}

/// An effectful op and the barrier that stands for it in the schedule.
///
/// The barrier's leading operands are the op's role operands in a fixed order
/// (`barrier::role_operand_count`), and its `dst` is the op's result. Every pass
/// that splits, renames or coalesces values rewrites them there, so they are what
/// is read here. A class can have several VRegs, and looking one up by class can
/// find a VReg in a register no other instruction agrees on.
struct Site<'a> {
    ctx: &'a LowerCtx<'a>,
    op: &'a EffectfulOp,
    at: SchedulePos,
    schedule: &'a [ScheduledInst],
}

/// What a call instruction names.
#[derive(Clone, Copy)]
enum CallTarget<'a> {
    Symbol(&'a Symbol),
    /// The register that holds the callee's address before the arguments are set up, and the
    /// one that holds it at the call.
    Address {
        from: Reg,
        at_call: Reg,
    },
}

impl CallTarget<'_> {
    /// The copy to make along with those of the arguments.
    fn copy(self) -> Option<(Reg, Reg)> {
        match self {
            CallTarget::Symbol(_) => None,
            CallTarget::Address { from, at_call } => Some((from, at_call)),
        }
    }
}

/// Lowers a load, store or call. `at` is where the barrier is that stands for it.
pub(super) fn lower_effectful_op(
    ctx: &LowerCtx,
    op: &EffectfulOp,
    at: SchedulePos,
    tail_call: Option<TailCall>,
) -> Result<Vec<MachInst>, CompileError> {
    let site = Site {
        ctx,
        op,
        at,
        schedule: &ctx.regs.per_block_insts[at.block_idx],
    };
    match op {
        EffectfulOp::Load { addr, ty, .. } => {
            let dst = site.result_reg()?;
            Ok(vec![load(ty, dst, site.memory_operand(addr, None)?)])
        }
        EffectfulOp::Store { addr, ty, .. } => {
            let src = site.role_reg(address_role_count(addr), "the stored value")?;
            Ok(vec![store(ty, site.memory_operand(addr, Some(src))?, src)])
        }
        EffectfulOp::Sync { op, ty, .. } => site.sync(*op, ty),
        EffectfulOp::Call { .. } => site.call(tail_call),
        EffectfulOp::Branch { .. }
        | EffectfulOp::Jump { .. }
        | EffectfulOp::Switch { .. }
        | EffectfulOp::Ret { .. } => Err(site.error("a terminator is not lowered here")),
    }
}

/// Copies an integer of `size` as a load of it would leave it, with zeros above.
fn zero_extend(size: OpSize, dst: Reg, src: Reg) -> MachInst {
    let (dst, src) = (Operand::Reg(dst), Operand::Reg(src));
    match size {
        OpSize::S8 => MachInst::MovzxBR { dst, src },
        OpSize::S16 => MachInst::MovzxWR { dst, src },
        _ => MachInst::MovRR { size, dst, src },
    }
}

impl Site<'_> {
    fn barrier(&self) -> &ScheduledInst {
        &self.schedule[self.at.pos]
    }

    fn error(&self, what: &str) -> CompileError {
        let barrier = self.barrier();
        let regs: Vec<Option<Reg>> = barrier
            .operands
            .iter()
            .map(|&v| self.ctx.regs.reg(v))
            .collect();
        self.ctx.error(
            "lowering",
            format!(
                "{what}, for {:?} at block {}, instruction {}: {barrier:?} has registers {regs:?}",
                self.op, self.at.block_idx, self.at.pos
            ),
        )
    }

    fn role(&self, i: usize) -> Option<VReg> {
        let roles = role_operand_count(self.op);
        self.barrier().operands.iter().take(roles).nth(i).copied()
    }

    fn role_reg(&self, i: usize, what: &str) -> Result<Reg, CompileError> {
        self.role(i)
            .and_then(|v| self.ctx.regs.reg(v))
            .ok_or_else(|| self.error(&format!("no register for {what}")))
    }

    fn result_reg(&self) -> Result<Reg, CompileError> {
        self.ctx
            .regs
            .reg(self.barrier().dst)
            .ok_or_else(|| self.error("no register for the result"))
    }

    /// The memory operand of a load or store, from its leading roles.
    ///
    /// `also_read` is a register the access reads besides the address.
    fn memory_operand(
        &self,
        addr: &EffOperand,
        also_read: Option<Reg>,
    ) -> Result<Addr, CompileError> {
        let EffOperand::Folded(folded) = addr else {
            let reg = self.role_reg(0, "the address")?;
            return Ok(self.refolded(also_read).unwrap_or_else(|| at(reg)));
        };
        let (mut operand, index_role) = match folded.base {
            FoldedBase::Reg(_) => (at(self.role_reg(0, "the address base")?), 1),
            FoldedBase::StackSlot(slot) => (user_slot_addr(self.ctx, slot), 0),
        };
        if folded.index.is_some() {
            operand.index = Some(self.role_reg(index_role, "the address index")?);
            operand.scale = folded.scale;
        }
        operand.disp += folded.disp;
        Ok(operand)
    }

    /// The addressing mode that computes what the `Addr` op behind role 0 did,
    /// when the registers that op read still hold its operands here.
    ///
    /// They do unless the `Addr` or an instruction after it wrote its result there
    /// or, like a call, clobbered them. The allocator may reuse them at once, since
    /// the `Addr` can be the last to read them. `also_read` must be none of them.
    fn refolded(&self, also_read: Option<Reg>) -> Option<Addr> {
        let addr = self.role(0)?;
        // After coalescing several instructions can write one VReg. The last one
        // before the access made the value it reads.
        let made_at = self.schedule[..self.at.pos]
            .iter()
            .rposition(|i| i.dst == addr)?;
        let made_by = &self.schedule[made_at];
        let Op::Pure(PureOp::Addr { scale, disp }) = made_by.op else {
            return None;
        };
        let reg_of = |v: VReg| self.ctx.regs.reg(v);
        let base = reg_of(*made_by.operands.first()?)?;
        let index = match made_by.operands.get(1) {
            Some(&v) if scale != 0 => Some(reg_of(v)?),
            _ => None,
        };

        let since = &self.schedule[made_at..self.at.pos];
        let is_lost = |r: Reg| {
            also_read == Some(r)
                || since
                    .iter()
                    .any(|i| reg_of(i.dst) == Some(r) || op_clobbers(&i.op, r))
        };
        if is_lost(base) || index.is_some_and(is_lost) {
            return None;
        }
        Some(Addr {
            base: Some(base),
            index,
            scale,
            disp,
        })
    }

    /// Takes memory from the stack, above the space the frame keeps for calls. RSP stays a
    /// multiple of 16.
    fn stack_allocate(&self) -> Result<Vec<MachInst>, CompileError> {
        let bytes = self.role_reg(0, "the size")?;
        let size = OpSize::S64;
        let scratch = Operand::Reg(SCRATCH_GPR);
        let rounding = STACK_ALIGN as i32;
        let below = self.ctx.frame.outgoing_arg_space as i32;
        let address = Addr::new(Some(Reg::RSP), None, 1, below);
        let result = Operand::Reg(self.result_reg()?);
        Ok(vec![
            MachInst::Lea {
                size,
                dst: scratch.clone(),
                addr: Addr::new(Some(bytes), None, 1, rounding - 1),
            },
            MachInst::AndRI {
                size,
                dst: scratch.clone(),
                imm: -rounding,
            },
            MachInst::SubRR {
                size,
                dst: Operand::Reg(Reg::RSP),
                src: scratch,
            },
            MachInst::Lea {
                size,
                dst: result,
                addr: address,
            },
        ])
    }

    /// Lowers a volatile or atomic access. A value the instruction overwrites is
    /// first copied to the scratch register, since its own may be read again.
    fn sync(&self, op: SyncOp, ty: &Type) -> Result<Vec<MachInst>, CompileError> {
        match op {
            SyncOp::Fence => return Ok(vec![MachInst::Mfence]),
            SyncOp::CompilerFence => return Ok(Vec::new()),
            SyncOp::Asm(asm) => return self.machine_code(asm, ty),
            SyncOp::StackAllocate => return self.stack_allocate(),
            SyncOp::StackSave => {
                return Ok(vec![copy_word(self.result_reg()?, Reg::RSP)]);
            }
            SyncOp::StackRestore => {
                let saved = self.role_reg(0, "the stack pointer")?;
                return Ok(vec![copy_word(Reg::RSP, saved)]);
            }
            _ => {}
        }
        let addr = at(self.role_reg(0, "the address")?);
        let value = |i: usize| self.role_reg(1 + i, "an atomic operand");
        match op {
            SyncOp::Load => {
                let inst = load(ty, self.result_reg()?, addr);
                return Ok(vec![MachInst::Volatile(Box::new(inst))]);
            }
            SyncOp::Store => {
                let inst = store(ty, addr, value(0)?);
                return Ok(vec![MachInst::Volatile(Box::new(inst))]);
            }
            _ if !ty.is_integer() => {
                return Err(self.error("an atomic operation on a type that is not an integer"));
            }
            _ => {}
        }
        let size = OpSize::from_int_type(ty);
        let copy = copy_word;
        let reg = Operand::Reg(SCRATCH_GPR);
        let mut insts = Vec::new();
        let old = match op {
            SyncOp::CompareExchange => {
                insts.push(copy(SCRATCH_GPR, value(1)?));
                insts.push(copy(Reg::RAX, value(0)?));
                insts.push(MachInst::LockCmpxchg {
                    size,
                    addr,
                    src: reg,
                });
                Reg::RAX
            }
            SyncOp::Update(op) => {
                let src = Operand::Reg(value(0)?);
                return Ok(vec![MachInst::LockAluMR {
                    op,
                    size,
                    addr,
                    src,
                }]);
            }
            SyncOp::Fetch(op @ (AluOp::Add | AluOp::Sub)) => {
                insts.push(copy(SCRATCH_GPR, value(0)?));
                if op == AluOp::Sub {
                    insts.push(MachInst::Neg {
                        size: OpSize::S64,
                        dst: reg.clone(),
                    });
                }
                insts.push(MachInst::LockXadd { size, addr, reg });
                SCRATCH_GPR
            }
            SyncOp::Fetch(op) => {
                let first = load(ty, Reg::RAX, addr.clone());
                insts.push(MachInst::Volatile(Box::new(first)));
                insts.push(MachInst::LockFetchLoop {
                    op,
                    size,
                    addr,
                    src: Operand::Reg(value(0)?),
                });
                Reg::RAX
            }
            _ => {
                insts.push(copy(SCRATCH_GPR, value(0)?));
                insts.push(MachInst::Xchg { size, addr, reg });
                SCRATCH_GPR
            }
        };
        if op.has_result() {
            insts.push(zero_extend(size, self.result_reg()?, old));
        }
        Ok(insts)
    }

    /// Runs machine code between the copies that bring its operands to where it reads them
    /// and the one that takes its result away.
    fn machine_code(&self, asm: AsmOp, ty: &Type) -> Result<Vec<MachInst>, CompileError> {
        let code = &self.ctx.st.func.machine_code[asm.code as usize];
        let mut copies = Vec::with_capacity(code.inputs.len());
        for (i, &to) in code.inputs.iter().enumerate() {
            copies.push((self.role_reg(i, "an operand of machine code")?, to));
        }
        let mut insts = Vec::new();
        for step in sequentialize_copies(&copies, SCRATCH_GPR) {
            let CopyStep::Move(src, dst) = step else {
                return Err(self.error("an XMM register among the operands of machine code"));
            };
            insts.push(MachInst::MovRR {
                size: OpSize::S64,
                dst: Operand::Reg(dst),
                src: Operand::Reg(src),
            });
        }
        insts.push(MachInst::Asm(Arc::clone(code)));
        if let Some(from) = code.output {
            insts.push(zero_extend(
                OpSize::from_int_type(ty),
                self.result_reg()?,
                from,
            ));
        }
        Ok(insts)
    }

    fn call(&self, tail_call: Option<TailCall>) -> Result<Vec<MachInst>, CompileError> {
        let EffectfulOp::Call {
            callee,
            arg_tys,
            ret_tys,
            conv,
            variadic,
            ..
        } = self.op
        else {
            return Err(self.error("not a call"));
        };
        let locs = conv.assign_args(arg_tys);
        // The setup writes the registers of the arguments, and those a variadic callee is told
        // of its arguments in. The epilogue before a tail call restores the callee-saved ones.
        let is_overwritten = |reg: Reg| {
            locs.contains(&ArgLoc::Reg(reg))
                || tail_call.is_some() && !conv.caller_saved().contains(reg)
                || *variadic && (reg == Reg::RAX || conv.int_args().contains(&reg))
        };
        let target = match callee {
            Callee::Symbol(name) | Callee::ThreadLocal(name) => CallTarget::Symbol(name),
            Callee::Value(_) => {
                let from = self.role_reg(locs.len(), "the address it calls")?;
                let at_call = if is_overwritten(from) {
                    CALLEE_GPR
                } else {
                    from
                };
                CallTarget::Address { from, at_call }
            }
        };
        let sources = self.argument_sources(&locs)?;
        let mut insts = setup_call_args(*conv, arg_tys, &sources, target.copy(), SCRATCH_GPR);
        let mut reads: Vec<Reg> = locs
            .iter()
            .filter_map(|l| match l {
                ArgLoc::Reg(r) => Some(*r),
                ArgLoc::Stack { .. } | ArgLoc::Address { .. } => None,
            })
            .collect();

        match tail_call {
            // The jump goes behind this function's own prologue, so the frame
            // stays as it is and the recursion is a loop. The arguments are in
            // their ABI registers, which is what the body starts from. No return
            // address is pushed, so a deep recursion does not overflow the
            // return-address predictor.
            Some(TailCall::SelfEntry(entry)) => {
                insts.push(MachInst::Jmp { target: entry });
                return Ok(insts);
            }
            Some(TailCall::Other) => {
                insts.extend(stack_args_over_own(
                    *conv,
                    arg_tys,
                    self.ctx.frame,
                    SCRATCH_GPR,
                ));
                insts.push(match target {
                    CallTarget::Symbol(name) => MachInst::TailCallDirect {
                        target: name.clone(),
                        reads,
                    },
                    CallTarget::Address { at_call, .. } => MachInst::TailCallIndirect {
                        target: Operand::Reg(at_call),
                        reads,
                    },
                });
                return Ok(insts);
            }
            None => {}
        }

        if *variadic {
            insts.extend(self.variadic_setup(*conv, &locs, &mut reads));
        }
        insts.push(match target {
            CallTarget::Symbol(name) => MachInst::CallDirect {
                target: name.clone(),
                thread_local: matches!(callee, Callee::ThreadLocal(_)),
                conv: *conv,
                reads,
            },
            CallTarget::Address { at_call, .. } => MachInst::CallIndirect {
                target: Operand::Reg(at_call),
                conv: *conv,
                reads,
            },
        });

        let stack_bytes = conv.stack_arg_bytes(arg_tys);
        if stack_bytes > 0 {
            insts.push(MachInst::AddRI {
                size: OpSize::S64,
                dst: Operand::Reg(Reg::RSP),
                imm: stack_bytes,
            });
        }
        if let Some(ty) = ret_tys.first() {
            insts.extend(self.result_move(ty));
        }
        Ok(insts)
    }

    /// Tells a variadic callee where its floating-point arguments are. Only a callee
    /// declared `...` is told, so declaring a variadic function with a fixed signature
    /// and passing it a double is wrong.
    fn variadic_setup(
        &self,
        conv: CallConv,
        locs: &[ArgLoc],
        reads: &mut Vec<Reg>,
    ) -> Vec<MachInst> {
        match conv {
            // AL is the number of vector registers that hold arguments (System V
            // AMD64 ABI 3.2.3). A variadic callee saves XMM0-7 only when it is not
            // zero.
            //
            // `xor al, al` would be shorter for zero, but it writes EFLAGS, which may
            // be live across the argument setup.
            CallConv::SysV => {
                let in_xmm = reads.iter().filter(|r| r.is_xmm()).count();
                reads.push(Reg::RAX);
                vec![MachInst::MovRI {
                    size: OpSize::S8,
                    dst: Operand::Reg(Reg::RAX),
                    imm: in_xmm as i64,
                }]
            }
            // One in an XMM register is also in the integer register of its position,
            // which is where the callee looks for every argument.
            CallConv::Win64 => {
                let positions = conv.int_args().iter().zip(locs);
                let floats = positions.filter_map(|(&int, loc)| match *loc {
                    ArgLoc::Reg(reg) if reg.is_xmm() => Some((int, reg)),
                    _ => None,
                });
                let floats: Vec<(Reg, Reg)> = floats.collect();
                reads.extend(floats.iter().map(|&(int, _)| int));
                let copy = |(int, xmm)| MachInst::MovqFromXmm {
                    dst: Operand::Reg(int),
                    src: Operand::Reg(xmm),
                };
                floats.into_iter().map(copy).collect()
            }
            CallConv::Interrupt { .. } => {
                unreachable!("no call is made as an interrupt, which `check_abi` establishes")
            }
        }
    }

    /// Where each argument is before the call.
    ///
    /// One the ABI passes on the stack is pushed, and a push can read memory, so
    /// the allocator may leave it, or the address of what is copied, in its frame slot. That is what lets a call
    /// with 14 arguments fit: the barrier reads all of them at one instruction.
    fn argument_sources(&self, locs: &[ArgLoc]) -> Result<Vec<ArgSrc>, CompileError> {
        locs.iter()
            .enumerate()
            .map(|(i, loc)| {
                let slot = self.role(i).and_then(|v| self.ctx.regs.slot(v));
                match (loc, slot) {
                    (ArgLoc::Stack { .. } | ArgLoc::Address { .. }, Some(slot)) => {
                        Ok(ArgSrc::Mem(spill_addr(self.ctx.frame, slot as i32)))
                    }
                    _ => self.role_reg(i, &format!("argument {i}")).map(ArgSrc::Reg),
                }
            })
            .collect()
    }

    /// Moves a call's first result to the register its readers expect it in. With no
    /// register for it, nothing reads it.
    fn result_move(&self, ty: &Type) -> Vec<MachInst> {
        match self.ctx.regs.reg(self.barrier().dst) {
            Some(to) => value_move(ty, return_regs(slice::from_ref(ty))[0], to),
            None => Vec::new(),
        }
    }
}

fn copy_word(dst: Reg, src: Reg) -> MachInst {
    MachInst::MovRR {
        size: OpSize::S64,
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
    }
}
