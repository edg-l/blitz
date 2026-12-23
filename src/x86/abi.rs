//! SystemV AMD64 ABI calling convention support.

use std::cmp::Reverse;

use crate::ir::types::Type;
use crate::x86::addr::Addr;
use crate::x86::inst::{MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

fn align_up(value: u32, alignment: u32) -> u32 {
    (value + alignment - 1) & !(alignment - 1)
}

// ── 8.1 Calling convention data ───────────────────────────────────────────────

pub const GPR_ARG_REGS: [Reg; 6] = [Reg::RDI, Reg::RSI, Reg::RDX, Reg::RCX, Reg::R8, Reg::R9];

pub const FP_ARG_REGS: [Reg; 8] = [
    Reg::XMM0,
    Reg::XMM1,
    Reg::XMM2,
    Reg::XMM3,
    Reg::XMM4,
    Reg::XMM5,
    Reg::XMM6,
    Reg::XMM7,
];

pub const GPR_RETURN_REG: Reg = Reg::RAX;
/// Second GPR return register for 128-bit integer returns.
pub const GPR_RETURN_REG2: Reg = Reg::RDX;
pub const FP_RETURN_REG: Reg = Reg::XMM0;

/// Registers the callee must preserve across a call.
pub const CALLEE_SAVED: [Reg; 6] = [Reg::RBX, Reg::RBP, Reg::R12, Reg::R13, Reg::R14, Reg::R15];

/// The one register the compiler keeps for itself, never allocated to a value.
///
/// Lowering already used R11 as a scratch in four places -- the three-address
/// fixup for `dst == src_b`, 64-bit constant materialisation into an XMM, and
/// parallel-copy cycle breaking -- while `allocatable_order` still handed it
/// out. A value allocated there was clobbered by any of them, and a phi copy
/// that *read* R11 inside a cycle hung `sequentialize_copies` outright, since
/// parking the scratch in itself makes no progress. Excluded from
/// `allocatable_order`, which is what makes all of those sound: no value can
/// be in it, so nothing it holds can be lost.
///
/// XMM cycles park here too, through `movq`, so no XMM register has to be
/// reserved alongside it.
pub const SCRATCH_GPR: Reg = Reg::R11;

/// GPR registers clobbered by a call (caller-saved).
pub const CALLER_SAVED_GPR: [Reg; 9] = [
    Reg::RAX,
    Reg::RCX,
    Reg::RDX,
    Reg::RSI,
    Reg::RDI,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R11,
];

/// All XMM registers are caller-saved in the SystemV AMD64 ABI.
pub const CALLER_SAVED_XMM: [Reg; 16] = [
    Reg::XMM0,
    Reg::XMM1,
    Reg::XMM2,
    Reg::XMM3,
    Reg::XMM4,
    Reg::XMM5,
    Reg::XMM6,
    Reg::XMM7,
    Reg::XMM8,
    Reg::XMM9,
    Reg::XMM10,
    Reg::XMM11,
    Reg::XMM12,
    Reg::XMM13,
    Reg::XMM14,
    Reg::XMM15,
];

// ── 8.2 Argument assignment ───────────────────────────────────────────────────

/// Where a single function argument is passed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArgLoc {
    Reg(Reg),
    /// Offset from RSP at the call site (before CALL pushes the return address).
    Stack {
        offset: i32,
    },
}

/// The SystemV AMD64 class of a value passed or returned by value (§3.2.3).
///
/// Only the two scalar classes are implemented: a value of `INTEGER` class
/// travels in a GPR, one of `SSE` class in the low lane of an XMM register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiClass {
    Integer,
    Sse,
}

/// The class of `ty`, or why it cannot cross a call boundary.
///
/// `V128` is `SSE` plus `SSEUP` in the ABI, a whole XMM register, which the
/// argument moves and the return copy do not implement: they move 64 bits.
/// `Flags` and `Pair` are internal to the IR and have no ABI form at all.
pub fn classify(ty: &Type) -> Result<AbiClass, String> {
    match ty {
        Type::I8 | Type::I16 | Type::I32 | Type::I64 => Ok(AbiClass::Integer),
        Type::F32 | Type::F64 => Ok(AbiClass::Sse),
        Type::V128 => Err("a 128-bit vector cannot be passed or returned by value".into()),
        Type::Flags => Err("a flags value cannot be passed or returned".into()),
        Type::Pair(..) => Err("a pair cannot be passed or returned as one value".into()),
    }
}

/// Check that a signature is one this backend can call or be called with:
/// every parameter and the return value classify, and at most one value is
/// returned (RAX or XMM0; the two-register returns are not implemented).
///
/// `compile` runs this on the function's own signature and on every call it
/// makes, so everything past it, `assign_args` first, may assume it holds.
pub fn check_signature(param_types: &[Type], return_types: &[Type]) -> Result<(), String> {
    for (i, ty) in param_types.iter().enumerate() {
        classify(ty).map_err(|why| format!("parameter {i} ({ty:?}): {why}"))?;
    }
    if return_types.len() > 1 {
        return Err(format!(
            "{} return values; at most one is supported",
            return_types.len()
        ));
    }
    for ty in return_types {
        classify(ty).map_err(|why| format!("return value ({ty:?}): {why}"))?;
    }
    Ok(())
}

/// Assign argument locations for a function call per the SystemV AMD64 ABI.
///
/// `INTEGER` arguments consume GPR slots and `SSE` arguments XMM slots.
/// Arguments that exceed the available register slots are placed on the stack
/// at 8-byte intervals starting at offset 0.
///
/// Every type must classify; `check_signature` establishes that at entry.
pub fn assign_args(param_types: &[Type]) -> Vec<ArgLoc> {
    let mut gpr_idx = 0usize;
    let mut fp_idx = 0usize;
    let mut stack_offset = 0i32;
    let mut locs = Vec::with_capacity(param_types.len());

    for ty in param_types {
        let class = classify(ty)
            .unwrap_or_else(|why| panic!("assign_args: {why}; check_signature admits no {ty:?}"));
        let (regs, idx): (&[Reg], &mut usize) = match class {
            AbiClass::Integer => (&GPR_ARG_REGS, &mut gpr_idx),
            AbiClass::Sse => (&FP_ARG_REGS, &mut fp_idx),
        };
        let loc = if let Some(&r) = regs.get(*idx) {
            *idx += 1;
            ArgLoc::Reg(r)
        } else {
            let off = stack_offset;
            stack_offset += 8;
            ArgLoc::Stack { offset: off }
        };
        locs.push(loc);
    }
    locs
}

/// Bytes RSP moves to pass a call's stack arguments, padded to keep
/// `RSP % 16 == 0` at the `call`.
///
/// SystemV AMD64 (§3.2.2) requires the stack 16-byte aligned at the call, and
/// the frame layout below already establishes that for the body, so an odd
/// number of stack arguments is the only thing that can break it: each is one
/// `push`. The padding is part of the same number as the arguments because the
/// setup and the cleanup after the `call` have to move RSP by the same amount,
/// and deriving that twice is how the two come to disagree.
pub fn stack_arg_bytes(param_types: &[Type]) -> i32 {
    let n_stack = assign_args(param_types)
        .iter()
        .filter(|l| matches!(l, ArgLoc::Stack { .. }))
        .count() as i32;
    (n_stack + n_stack % 2) * 8
}

// ── 8.3 Stack frame layout ────────────────────────────────────────────────────

/// Describes the stack frame layout for a function.
#[derive(Debug, Clone)]
pub struct FrameLayout {
    /// Total bytes subtracted from RSP in the prologue (after callee-saved pushes).
    /// Zero for leaf functions and for red-zone functions.
    pub frame_size: u32,
    /// Offset from `spill_base` to the first spill slot.
    /// - When `uses_frame_pointer`: negative offset from RBP.
    /// - When `!uses_frame_pointer && use_red_zone`: negative offset from RSP (into red zone).
    /// - When `!uses_frame_pointer && !use_red_zone`: non-negative offset from RSP (within frame).
    pub spill_offset: i32,
    /// Which callee-saved registers are actually used and must be preserved.
    pub callee_saved: Vec<Reg>,
    pub uses_frame_pointer: bool,
    /// Space reserved for stack arguments passed to callees.
    pub outgoing_arg_space: u32,
    /// True if the function has no calls, no callee-saved registers, and no spills.
    /// When true, the prologue and epilogue emit nothing (only a bare `ret`).
    pub is_leaf: bool,
    /// True when we can use the System V AMD64 red zone (128 bytes below RSP) for spills
    /// instead of adjusting RSP. Only valid for leaf functions with no callee-saved registers.
    pub use_red_zone: bool,
    /// The base register for spill slot addressing (RBP when frame pointer is used, RSP otherwise).
    pub spill_base: Reg,
}

impl FrameLayout {
    /// How far above `spill_base` the canonical frame address is in the function's
    /// body: where RSP was before the call pushed the return address (System V ABI,
    /// section 3.7).
    pub fn cfa_offset(&self) -> i32 {
        const WORD: i32 = 8;
        let pushed = if self.uses_frame_pointer {
            WORD // The caller's RBP, which RBP points at.
        } else {
            self.callee_saved.len() as i32 * WORD + self.frame_size as i32
        };
        pushed + WORD
    }
}

/// What a frame has to have or do without, whatever the function needs.
#[derive(Debug, Clone, Copy)]
pub struct FrameRules {
    /// RBP points at the caller's.
    pub frame_pointer: bool,
    /// The 128 bytes below RSP are the function's to use (System V ABI, section 3.2.2).
    pub red_zone: bool,
}

impl Default for FrameRules {
    fn default() -> Self {
        FrameRules {
            frame_pointer: false,
            red_zone: true,
        }
    }
}

/// Compute the stack frame layout.
///
/// Stack state on entry to the prologue (after the caller's CALL):
///   RSP % 16 == 8  (return address occupies 8 bytes)
///
/// With frame pointer: the prologue pushes RBP (RSP % 16 == 0), then callee-saved
/// registers. Without frame pointer: on entry RSP % 16 == 8, alignment must account
/// for only the callee-saved pushes.
///
/// `has_calls`: true if the function body contains any call instructions.
pub fn compute_frame_layout(
    spill_slots: u32,
    callee_saved_used: &[Reg],
    outgoing_arg_space: u32,
    has_calls: bool,
    rules: FrameRules,
    user_stack_slots: u32,
) -> FrameLayout {
    // Total slots = regalloc spill slots + user-allocated stack slots.
    // User stack slots sit at higher offsets than regalloc spill slots.
    let total_slots = spill_slots + user_stack_slots;
    let uses_frame_pointer = rules.frame_pointer;
    let n_callee = callee_saved_used.len() as u32;

    // Leaf: no calls, no callee-saved, no spills (including user stack slots).
    // A leaf has no prologue, so a forced frame pointer makes it something else.
    let is_leaf =
        !has_calls && !uses_frame_pointer && callee_saved_used.is_empty() && total_slots == 0;

    // Red zone: usable only for leaf-like functions (no calls, no callee-saved pushed).
    // We must not push callee-saved regs when using the red zone because the ABI guarantees
    // only the 128 bytes *below* the current RSP, and any push would shift RSP.
    let use_red_zone = rules.red_zone
        && !has_calls
        && callee_saved_used.is_empty()
        && !uses_frame_pointer
        && total_slots > 0
        && total_slots * 8 <= 128;

    let (frame_size, spill_offset) = if is_leaf {
        // Nothing needed: no frame allocated, no spill area.
        (0, 0)
    } else if use_red_zone {
        // No RSP adjustment. Spill slots live in the red zone below RSP.
        // Layout: slot 0 at [RSP - total_slots*8], slot 1 at [RSP - total_slots*8 + 8], ...
        //         slot N-1 at [RSP - 8]. All fit within the 128-byte red zone.
        (0, -(total_slots as i32 * 8))
    } else if uses_frame_pointer {
        // With frame pointer: push rbp shifts RSP to RSP % 16 == 0.
        // Each callee-saved push shifts RSP by 8.
        // We need (callee_push_bytes + frame_size) % 16 == 0.
        let raw = total_slots * 8 + outgoing_arg_space;
        let callee_push_bytes = n_callee * 8;
        let fs = align_up(callee_push_bytes + raw, 16) - callee_push_bytes;
        // Spills are addressed as [RBP - (n_callee*8 + total_slots*8)].
        let so = -((n_callee as i32 + total_slots as i32) * 8);
        (fs, so)
    } else {
        // Without frame pointer: on entry RSP % 16 == 8 (return address pushed).
        // After callee-saved pushes: total pushed = 8 (ret addr) + n_callee * 8.
        // We need (8 + n_callee*8 + frame_size) % 16 == 0.
        let raw = total_slots * 8 + outgoing_arg_space;
        let total_pushed_before_sub = 8 + n_callee * 8;
        let fs = align_up(total_pushed_before_sub + raw, 16) - total_pushed_before_sub;
        // Spills are at [RSP + outgoing_arg_space] after `sub rsp, frame_size`.
        let so = outgoing_arg_space as i32;
        (fs, so)
    };

    let spill_base = if uses_frame_pointer {
        Reg::RBP
    } else if use_red_zone {
        // Red zone: spills below RSP (negative offsets from RSP).
        Reg::RSP
    } else {
        Reg::RSP
    };

    FrameLayout {
        frame_size,
        spill_offset,
        callee_saved: callee_saved_used.to_vec(),
        uses_frame_pointer,
        outgoing_arg_space,
        is_leaf,
        use_red_zone,
        spill_base,
    }
}

// ── 8.4 Prologue ─────────────────────────────────────────────────────

/// The function prologue.
///
/// For leaf functions (`is_leaf == true`): nothing.
///
/// Otherwise:
///   push rbp; mov rbp, rsp  (only if `uses_frame_pointer`)
///   push `<callee-saved>`…    (in declaration order)
///   sub rsp, frame_size     (if non-zero and not using red zone)
pub fn prologue(layout: &FrameLayout) -> Vec<MachInst> {
    let mut insts = Vec::new();
    if layout.is_leaf {
        return insts;
    }
    let push = |r| MachInst::Push {
        src: Operand::Reg(r),
    };
    if layout.uses_frame_pointer {
        insts.push(push(Reg::RBP));
        insts.push(MachInst::MovRR {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RBP),
            src: Operand::Reg(Reg::RSP),
        });
    }
    insts.extend(layout.callee_saved.iter().copied().map(push));
    // Reserve the frame (skipped for red zone functions and when frame_size is 0).
    if layout.frame_size > 0 && !layout.use_red_zone {
        insts.push(MachInst::SubRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: layout.frame_size as i32,
        });
    }
    insts
}

// ── 8.5 Epilogue ──────────────────────────────────────────────────────────────

/// What a function runs before it leaves by a `ret` or a tail call: RSP and the
/// callee-saved registers back as the caller had them.
///
///   add rsp, frame_size   (if non-zero and not using red zone)
///   pop `<callee-saved>`…   (reverse order)
///   pop rbp               (only if `uses_frame_pointer`)
///
/// Both ways out use this one list, since they must move RSP by the same amount. A
/// tail call that tore down a different number of bytes than a return would leave
/// the callee reading its return address from the wrong place.
pub fn frame_teardown(layout: &FrameLayout) -> Vec<MachInst> {
    let mut insts = Vec::new();
    if layout.is_leaf {
        return insts;
    }
    if layout.frame_size > 0 && !layout.use_red_zone {
        insts.push(MachInst::AddRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: layout.frame_size as i32,
        });
    }
    let frame_pointer = layout.uses_frame_pointer.then_some(Reg::RBP);
    let restored = layout.callee_saved.iter().rev().copied();
    insts.extend(restored.chain(frame_pointer).map(|r| MachInst::Pop {
        dst: Operand::Reg(r),
    }));
    insts
}

// ── 8.6 Parallel copy sequentialization ──────────────────────────────────────

/// One step of a sequentialized parallel copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyStep {
    /// `src -> dst`: `(src, dst)`.
    Move(Reg, Reg),
    /// Exchange two XMM registers' whole contents. How an XMM cycle is
    /// broken: no XMM register is reserved, and parking a value in the GPR
    /// scratch keeps only 64 of a vector's 128 bits.
    Swap(Reg, Reg),
}

/// Given a set of simultaneous register copies `(src, dst)`, produce a
/// sequential ordering with the same effect.
///
/// Emits a copy as soon as its destination is not still needed as somebody
/// else's source. When nothing is emittable, every pending destination is also
/// a pending source, and the two register classes break that differently:
///
/// - **GPR**: one value is saved to `temp` and every pending copy that reads it
///   is redirected there, freeing its register. `temp` must be a register no
///   copy mentions -- `SCRATCH_GPR`, which is not allocatable for exactly this
///   reason.
/// - **XMM**: one pending copy's two registers are swapped, which completes
///   that copy and leaves the destination's old value where the source was, so
///   the copies reading either register are redirected to the other.
///
/// Either way each round emits a copy or retires one, so the loop terminates.
/// The classes are sequentialized apart: no copy crosses them.
///
/// Destinations must be distinct -- two values cannot land in one register --
/// but a source may fan out to several destinations, and a copy may be a
/// self-copy for a value already in place.
pub fn sequentialize_copies(copies: &[(Reg, Reg)], temp: Reg) -> Vec<CopyStep> {
    use std::collections::BTreeSet;

    debug_assert!(
        copies
            .iter()
            .map(|&(_, d)| d)
            .collect::<BTreeSet<_>>()
            .len()
            == copies.len(),
        "parallel copy has a repeated destination, so one value would be lost: {copies:?}"
    );
    debug_assert!(
        copies.iter().all(|&(s, d)| s.is_xmm() == d.is_xmm()),
        "a parallel copy between register classes is a conversion, not a copy: {copies:?}"
    );

    let (xmm, gpr): (Vec<Reg2Reg>, Vec<Reg2Reg>) =
        copies.iter().copied().partition(|&(s, _)| s.is_xmm());
    let mut result = sequentialize_gprs(&gpr, temp);
    result.extend(sequentialize_xmms(&xmm));
    result
}

/// The copies that are safe to emit now, in order, removed from `pending`: a
/// copy whose destination no pending copy still reads.
fn emit_unblocked(pending: &mut Vec<Reg2Reg>, result: &mut Vec<CopyStep>) {
    use std::collections::BTreeSet;
    loop {
        let srcs: BTreeSet<Reg> = pending.iter().map(|&(s, _)| s).collect();
        let Some(pos) = pending.iter().position(|&(_, d)| !srcs.contains(&d)) else {
            return;
        };
        let (s, d) = pending.remove(pos);
        result.push(CopyStep::Move(s, d));
    }
}

/// `sequentialize_copies` for GPRs: cycles park a value in `temp`.
fn sequentialize_gprs(copies: &[Reg2Reg], temp: Reg) -> Vec<CopyStep> {
    debug_assert!(
        !copies.iter().any(|&(s, d)| s == temp || d == temp),
        "parallel copy mentions the scratch register {temp:?}, whose value cycle \
         breaking overwrites: {copies:?}. It must not be allocatable -- see SCRATCH_GPR."
    );

    // A self-copy moves a value to where it already is.
    let mut pending: Vec<Reg2Reg> = copies.iter().copied().filter(|&(s, d)| s != d).collect();
    let mut result = Vec::new();
    loop {
        emit_unblocked(&mut pending, &mut result);
        if pending.is_empty() {
            return result;
        }
        // Nothing is safe to write yet. Park one source in `temp` and point its
        // readers at the copy.
        //
        // Never `temp` itself: after an earlier round redirected readers there,
        // `temp` is a source too, and parking it in itself rewrites nothing --
        // the loop would spin on an unchanged `pending`. A blocked set has at
        // least two distinct sources (every destination is also a source, and
        // self-copies are gone), so a non-`temp` one always exists.
        let blocked = pending
            .iter()
            .map(|&(s, _)| s)
            .find(|&s| s != temp)
            .expect("blocked parallel copy with no source other than the scratch register");
        result.push(CopyStep::Move(blocked, temp));
        for (src, _) in pending.iter_mut() {
            if *src == blocked {
                *src = temp;
            }
        }
    }
}

/// `sequentialize_copies` for XMM registers: cycles are broken by swaps.
fn sequentialize_xmms(copies: &[Reg2Reg]) -> Vec<CopyStep> {
    let mut pending: Vec<Reg2Reg> = copies.iter().copied().filter(|&(s, d)| s != d).collect();
    let mut result = Vec::new();
    loop {
        emit_unblocked(&mut pending, &mut result);
        let Some((s, d)) = pending.first().copied() else {
            return result;
        };
        // Every pending destination is a pending source. Swapping `s` and `d`
        // puts `s`'s value in `d`, which is that copy done, and `d`'s old value
        // in `s`: the copies that read `d` now read `s`, and any other reader of
        // `s` reads `d`.
        result.push(CopyStep::Swap(s, d));
        pending.remove(0);
        for (src, _) in pending.iter_mut() {
            if *src == d {
                *src = s;
            } else if *src == s {
                *src = d;
            }
        }
        pending.retain(|&(src, dst)| src != dst);
    }
}

/// Whether a parameter marker's value is already in a register before its
/// block's first instruction runs.
///
/// Two of the three kinds are: a **block** parameter, because the phi copies on
/// the edge wrote it, and a **register-passed** function parameter, because the
/// caller left it in its argument register. Both must therefore hold a register
/// of their own over the whole run of markers, however the scheduler ordered
/// them, and everything that models pressure or interference has to say so.
///
/// A **stack-passed** function parameter is the one that is not. Its value is in
/// the caller's frame and the marker lowers to the load that brings it into a
/// register, so it is an ordinary value defined where its marker sits. Counting
/// it as resident makes every parameter of the function interfere with every
/// other: fifteen integer parameters became a clique of fifteen where fourteen
/// colours exist, at a measured pressure of eight.
pub fn marker_is_entry_resident(op: &crate::ir::op::Op, arg_locs: &[ArgLoc]) -> bool {
    use crate::ir::op::{Op, PureOp};
    match op {
        Op::Pure(PureOp::BlockParam(..)) => true,
        Op::Pure(PureOp::Param(idx, _)) => {
            matches!(arg_locs.get(*idx as usize), Some(ArgLoc::Reg(_)))
        }
        _ => false,
    }
}

/// A single register-to-register copy, `(src, dst)`.
pub type Reg2Reg = (Reg, Reg);

// ── 8.6a Call site setup ──────────────────────────────────────────────────────

/// Where an argument's value is when the call sequence starts.
///
/// A register-position argument has to reach a specific register, so it comes
/// from one. **A stack-position argument does not**: it is pushed, and a push can
/// read memory, so the value may sit in a frame slot and never occupy a register
/// at all. That is the same fact `regalloc::fast` states about a jump's
/// arguments -- the phi copies on the edge read them out of their slots -- and it
/// is the difference between a 14-argument call compiling and needing more
/// registers at one instruction than the machine has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArgSrc {
    /// In this register.
    Reg(Reg),
    /// In memory at this address. Only legal for a stack-position argument.
    Mem(Addr),
}

/// Build the instruction sequence to set up arguments for a call.
///
/// `arg_types` are the parameter types; `arg_srcs` says where each argument's
/// value currently is (one per argument, in order). `temp` is a scratch register
/// available for cycle-breaking during parallel copy resolution and for moving a
/// value that cannot travel directly (must not overlap with any argument
/// register).
///
/// Returns a `Vec<MachInst>` that should be emitted immediately before the
/// CALL instruction.  Stack arguments are pushed right-to-left.
///
/// A register-position argument given as [`ArgSrc::Mem`] is a bug in the caller
/// rather than a shape to handle: the allocator is what decides where a value
/// lives, and it is told that those positions need a register.
pub fn setup_call_args(arg_types: &[Type], arg_srcs: &[ArgSrc], temp: Reg) -> Vec<MachInst> {
    assert_eq!(arg_types.len(), arg_srcs.len());

    let locs = assign_args(arg_types);
    let mut insts: Vec<MachInst> = Vec::new();

    // Push stack arguments right-to-left BEFORE doing register copies.
    // This ensures the stack-arg source registers are not yet clobbered by
    // moves that place other values into the ABI argument registers.
    let stack_args: Vec<(i32, ArgSrc)> = locs
        .iter()
        .zip(arg_srcs.iter())
        .filter_map(|(loc, src)| {
            if let ArgLoc::Stack { offset } = *loc {
                Some((offset, src.clone()))
            } else {
                None
            }
        })
        .collect();

    // Sort descending by offset (rightmost = highest offset pushed first).
    let mut stack_args = stack_args;
    stack_args.sort_by_key(|a| Reverse(a.0));

    // An odd number of pushes would leave RSP eight out at the `call`. The pad
    // goes below the arguments, so their offsets from RSP at the call are the
    // ones the callee reads.
    let pad = stack_arg_bytes(arg_types) - stack_args.len() as i32 * 8;
    if pad > 0 {
        insts.push(MachInst::SubRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: pad,
        });
    }

    // How far RSP has already moved below where the allocator computed frame
    // displacements from: the alignment pad, plus eight per push done so far. A
    // frame slot addressed off RSP is at a different displacement after each
    // push, and getting this wrong reads the neighbouring slot rather than
    // faulting. RBP-relative addresses are unaffected, which is why the base is
    // checked rather than assumed.
    let mut rsp_moved = pad.max(0);
    for (_, src) in stack_args {
        // `push` addresses no XMM register, and a stack argument slot is eight
        // bytes whatever it holds, so a floating-point argument travels through
        // the scratch GPR. It is free here for the same reason the copy
        // sequentialization below can use it: no value is in it.
        //
        // A value already in memory travels through the same scratch. `push m64`
        // exists and would be one instruction shorter, but it would still need
        // the displacement fixed up, so it buys only the load.
        match src {
            ArgSrc::Reg(r) if r.is_xmm() => {
                insts.push(MachInst::MovqFromXmm {
                    dst: Operand::Reg(temp),
                    src: Operand::Reg(r),
                });
                insts.push(MachInst::Push {
                    src: Operand::Reg(temp),
                });
            }
            ArgSrc::Reg(r) => insts.push(MachInst::Push {
                src: Operand::Reg(r),
            }),
            ArgSrc::Mem(mut addr) => {
                if addr.base == Some(Reg::RSP) {
                    addr.disp += rsp_moved;
                }
                insts.push(MachInst::MovRM {
                    size: OpSize::S64,
                    dst: Operand::Reg(temp),
                    addr,
                });
                insts.push(MachInst::Push {
                    src: Operand::Reg(temp),
                });
            }
        }
        rsp_moved += 8;
    }

    // Collect register-to-register copies.
    let reg_copies: Vec<(Reg, Reg)> = locs
        .iter()
        .zip(arg_srcs.iter())
        .filter_map(|(loc, src)| {
            let ArgLoc::Reg(dst) = *loc else { return None };
            let ArgSrc::Reg(src) = *src else {
                panic!("setup_call_args: register-position argument for {dst:?} is in memory")
            };
            if src != dst { Some((src, dst)) } else { None }
        })
        .collect();

    // Sequentialize register copies to handle cycles.
    // S64 is intentional per the SystemV AMD64 ABI: the caller is responsible for
    // zero/sign-extending sub-word values to fill the full 64-bit register before
    // the call. Using S64 here avoids partial register writes.
    for step in sequentialize_copies(&reg_copies, temp) {
        insts.extend(crate::emit::phi_elim::copy_step_insts(step, OpSize::S64));
    }

    insts
}

// ── 8.7 Caller-saved clobber set ──────────────────────────────────────────────

/// Returns all registers clobbered by a CALL instruction (caller-saved).
///
/// All XMM registers are caller-saved in the SystemV AMD64 ABI.
pub fn caller_saved_clobbers() -> Vec<Reg> {
    CALLER_SAVED_GPR
        .iter()
        .chain(CALLER_SAVED_XMM.iter())
        .copied()
        .collect()
}

// ── 8.8 Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;
    use crate::x86::encode::Encoder;

    // ── assign_args ──────────────────────────────────────────────────────────

    #[test]
    fn assign_args_three_i64() {
        let locs = assign_args(&[Type::I64, Type::I64, Type::I64]);
        assert_eq!(locs[0], ArgLoc::Reg(Reg::RDI));
        assert_eq!(locs[1], ArgLoc::Reg(Reg::RSI));
        assert_eq!(locs[2], ArgLoc::Reg(Reg::RDX));
    }

    #[test]
    fn assign_args_eight_i64_two_on_stack() {
        let types = vec![Type::I64; 8];
        let locs = assign_args(&types);
        // First 6 in registers.
        assert_eq!(locs[0], ArgLoc::Reg(Reg::RDI));
        assert_eq!(locs[1], ArgLoc::Reg(Reg::RSI));
        assert_eq!(locs[2], ArgLoc::Reg(Reg::RDX));
        assert_eq!(locs[3], ArgLoc::Reg(Reg::RCX));
        assert_eq!(locs[4], ArgLoc::Reg(Reg::R8));
        assert_eq!(locs[5], ArgLoc::Reg(Reg::R9));
        // Last 2 on stack.
        assert_eq!(locs[6], ArgLoc::Stack { offset: 0 });
        assert_eq!(locs[7], ArgLoc::Stack { offset: 8 });
    }

    #[test]
    fn assign_args_mixed_int_float() {
        // (i64, f64, i64, f64) -> RDI, XMM0, RSI, XMM1
        let types = [Type::I64, Type::F64, Type::I64, Type::F64];
        let locs = assign_args(&types);
        assert_eq!(locs[0], ArgLoc::Reg(Reg::RDI));
        assert_eq!(locs[1], ArgLoc::Reg(Reg::XMM0));
        assert_eq!(locs[2], ArgLoc::Reg(Reg::RSI));
        assert_eq!(locs[3], ArgLoc::Reg(Reg::XMM1));
    }

    // ── compute_frame_layout ─────────────────────────────────────────────────

    #[test]
    fn frame_layout_no_spills_no_callee_saved() {
        // No calls, no spills, no callee-saved: leaf function, frame_size == 0.
        let layout = compute_frame_layout(0, &[], 0, false, FrameRules::default(), 0);
        assert_eq!(layout.frame_size, 0);
        assert!(layout.callee_saved.is_empty());
        assert!(layout.is_leaf);
    }

    #[test]
    fn frame_layout_two_spill_slots_with_fp() {
        // Force frame pointer. 2 spill slots = 16 bytes. After push RBP (RSP%16==0),
        // 0 callee-saved pushes. 16 bytes is already 16-byte aligned.
        let layout = compute_frame_layout(2, &[], 0, true, WITH_FRAME_POINTER, 0);
        assert_eq!(layout.frame_size, 16);
        assert!(layout.uses_frame_pointer);
    }

    #[test]
    fn frame_layout_alignment_with_one_callee_saved_with_fp() {
        // Force frame pointer. 1 callee-saved push = 8 bytes (RSP%16 == 8 after push RBP + 1 push).
        // If spill_slots=0, outgoing=0: raw=0, callee_push=8, misalign=8 → pad 8.
        let layout = compute_frame_layout(0, &[Reg::RBX], 0, true, WITH_FRAME_POINTER, 0);
        assert_eq!(layout.frame_size, 8);
    }

    #[test]
    fn frame_layout_outgoing_arg_space_with_fp() {
        // Force frame pointer. outgoing_arg_space = 16 (two stack args), no spills, no callee-saved.
        // raw=16, callee_push=0, misalign=0 → frame_size=16.
        let layout = compute_frame_layout(0, &[], 16, true, WITH_FRAME_POINTER, 0);
        assert_eq!(layout.frame_size, 16);
    }

    #[test]
    fn frame_layout_spill_offset_with_fp() {
        // Force frame pointer. 3 spill slots, no callee-saved.
        // spill_offset = -(0 + 3)*8 = -24.
        let layout = compute_frame_layout(3, &[], 0, true, WITH_FRAME_POINTER, 0);
        assert_eq!(layout.spill_offset, -24);
        assert!(layout.uses_frame_pointer);
    }

    #[test]
    fn frame_layout_leaf_no_prologue() {
        // No calls, no spills, no callee-saved: pure leaf.
        let layout = compute_frame_layout(0, &[], 0, false, FrameRules::default(), 0);
        assert!(layout.is_leaf);
        assert!(!layout.uses_frame_pointer);
        assert_eq!(layout.frame_size, 0);
        assert!(!layout.use_red_zone);
    }

    const WITH_FRAME_POINTER: FrameRules = FrameRules {
        frame_pointer: true,
        red_zone: true,
    };

    #[test]
    fn frame_layout_without_red_zone_moves_rsp() {
        let rules = FrameRules {
            red_zone: false,
            ..Default::default()
        };
        let layout = compute_frame_layout(2, &[], 0, false, rules, 0);
        assert!(!layout.use_red_zone);
        assert_eq!(layout.spill_offset, 0);
        assert_eq!(layout.frame_size, 24);
    }

    #[test]
    fn frame_layout_red_zone_eligible() {
        // No calls, 2 spill slots, no callee-saved: use red zone.
        // slot 0 at [RSP - 2*8] = [RSP - 16], slot 1 at [RSP - 8].
        let layout = compute_frame_layout(2, &[], 0, false, FrameRules::default(), 0);
        assert!(layout.use_red_zone);
        assert!(!layout.is_leaf);
        assert_eq!(layout.frame_size, 0);
        assert_eq!(layout.spill_offset, -16); // -(2 * 8)
        assert_eq!(layout.spill_base, Reg::RSP);
    }

    #[test]
    fn frame_layout_red_zone_ineligible_has_calls() {
        // Has calls: red zone must not be used.
        let layout = compute_frame_layout(2, &[], 0, true, FrameRules::default(), 0);
        assert!(!layout.use_red_zone);
    }

    #[test]
    fn frame_layout_red_zone_ineligible_too_many_spills() {
        // 17 spill slots * 8 = 136 bytes > 128: red zone ineligible.
        let layout = compute_frame_layout(17, &[], 0, false, FrameRules::default(), 0);
        assert!(!layout.use_red_zone);
    }

    #[test]
    fn frame_layout_red_zone_ineligible_callee_saved() {
        // Has callee-saved registers: red zone must not be used.
        let layout = compute_frame_layout(2, &[Reg::RBX], 0, false, FrameRules::default(), 0);
        assert!(!layout.use_red_zone);
    }

    #[test]
    fn frame_layout_no_fp_alignment() {
        // Without frame pointer, has_calls=true, 0 spills, 1 callee-saved (RBX).
        // On entry RSP%16==8. total_pushed_before_sub = 8 + 8 = 16. raw=0. misalign=0. frame_size=0.
        let layout = compute_frame_layout(0, &[Reg::RBX], 0, true, FrameRules::default(), 0);
        assert!(!layout.uses_frame_pointer);
        assert_eq!(layout.frame_size, 0);
        assert_eq!(layout.spill_base, Reg::RSP);
    }

    #[test]
    fn frame_layout_no_fp_spill_offset() {
        // Without frame pointer, has_calls=true, 2 spills, no callee-saved.
        // total_pushed_before_sub = 8. raw=16. misalign=(8+16)%16=8 → frame_size=16+8=24.
        // spill_offset = outgoing_arg_space = 0.
        let layout = compute_frame_layout(2, &[], 0, true, FrameRules::default(), 0);
        assert!(!layout.uses_frame_pointer);
        assert_eq!(layout.spill_offset, 0);
        assert_eq!(layout.spill_base, Reg::RSP);
        // frame_size: total_pushed=8, raw=16, misalign=24%16=8, frame_size=16+8=24.
        assert_eq!(layout.frame_size, 24);
    }

    #[test]
    fn frame_layout_force_frame_pointer() {
        // force_frame_pointer=true: uses_frame_pointer must be true regardless.
        let layout = compute_frame_layout(0, &[], 0, false, WITH_FRAME_POINTER, 0);
        assert!(layout.uses_frame_pointer);
        assert!(!layout.is_leaf, "a leaf has no prologue to set RBP up in");
    }

    #[test]
    fn frame_layout_backward_compat_force_fp() {
        // Force frame pointer: same as old behavior.
        // 3 callee-saved, 4 spills.
        // callee_push = 24, raw = 32, misalign = 56%16 = 8 → frame_size = 40.
        // spill_offset = -(3+4)*8 = -56.
        let layout = compute_frame_layout(
            4,
            &[Reg::RBX, Reg::R12, Reg::R13],
            0,
            true,
            WITH_FRAME_POINTER,
            0,
        );
        assert_eq!(layout.frame_size, 40);
        assert_eq!(layout.spill_offset, -56);
        assert!(layout.uses_frame_pointer);
    }

    use std::collections::{BTreeMap, BTreeSet};

    /// Simulate an emitted copy sequence and report what each register holds.
    ///
    /// Registers start holding a symbol naming themselves, so after a correct
    /// sequence every destination holds the symbol of its original source.
    fn simulate(seq: &[CopyStep], regs: &[Reg], temp: Reg) -> BTreeMap<Reg, Reg> {
        let mut state: BTreeMap<Reg, Reg> = regs.iter().map(|&r| (r, r)).collect();
        state.insert(temp, temp);
        for &step in seq {
            match step {
                CopyStep::Move(src, dst) => {
                    let v = *state.get(&src).unwrap_or(&src);
                    state.insert(dst, v);
                }
                CopyStep::Swap(a, b) => {
                    let (va, vb) = (state[&a], state[&b]);
                    state.insert(a, vb);
                    state.insert(b, va);
                }
            }
        }
        state
    }

    /// Every destination must end up holding the value its source held before
    /// the parallel copy, for every shape of copy set: chains, cycles, and a
    /// source fanning out to several destinations.
    fn check_parallel_copy(copies: &[(Reg, Reg)]) {
        let temp = SCRATCH_GPR;
        let regs: Vec<Reg> = copies
            .iter()
            .flat_map(|&(s, d)| [s, d])
            .filter(|&r| r != temp)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let seq = sequentialize_copies(copies, temp);
        let state = simulate(&seq, &regs, temp);
        for &(src, dst) in copies {
            assert_eq!(
                state[&dst], src,
                "after {copies:?} sequentialized to {seq:?}, {dst:?} holds {:?} but should hold \
                 the original {src:?}",
                state[&dst],
            );
        }
    }

    #[test]
    fn parallel_copy_shapes_are_all_correct() {
        use Reg::*;
        // A source feeding two destinations. `dst_map` in the cycle breaker is
        // keyed by source, so it keeps only one copy per source and any shape
        // that reaches the cycle path with a fan-out loses the other.
        check_parallel_copy(&[(RCX, R8), (RCX, R9)]);
        check_parallel_copy(&[(RCX, R8), (RCX, R9), (R8, RCX)]);
        check_parallel_copy(&[(RCX, R8), (RCX, R9), (R8, RCX), (R9, RDX)]);
        // Chains and cycles, with and without fan-out.
        check_parallel_copy(&[(RAX, RCX), (RCX, RDX)]);
        check_parallel_copy(&[(RAX, RCX), (RCX, RAX)]);
        check_parallel_copy(&[(RAX, RCX), (RCX, RDX), (RDX, RAX)]);
        check_parallel_copy(&[(RAX, RCX), (RCX, RAX), (RDX, RSI), (RSI, RDX)]);
        check_parallel_copy(&[(RAX, RCX), (RCX, RAX), (RAX, RDX)]);
        check_parallel_copy(&[(RAX, RCX), (RCX, RDX), (RDX, RAX), (RAX, RSI), (RCX, RDI)]);
        // Self-copies mixed in: a phi arg that is already in place.
        check_parallel_copy(&[(RAX, RAX), (RCX, RDX), (RDX, RCX)]);
    }

    /// The two register classes are sequentialized apart, so a cycle in each is
    /// resolved on its own: a GPR cycle through `SCRATCH_GPR`, an XMM cycle by
    /// swapping, which keeps every bit of a 128-bit value.
    #[test]
    fn parallel_copy_resolves_each_class_separately() {
        use Reg::*;
        check_parallel_copy(&[(XMM0, XMM1), (XMM1, XMM0)]);
        check_parallel_copy(&[(XMM0, XMM1), (XMM1, XMM0), (RAX, RCX), (RCX, RAX)]);
        check_parallel_copy(&[
            (XMM0, XMM1),
            (XMM1, XMM2),
            (XMM2, XMM0),
            (RAX, RDX),
            (RDX, RAX),
        ]);
        // Rotations, fan-out into a cycle and self-copies, as for GPRs.
        check_parallel_copy(&[(XMM0, XMM1), (XMM0, XMM2), (XMM1, XMM0)]);
        check_parallel_copy(&[(XMM0, XMM1), (XMM1, XMM2), (XMM2, XMM3), (XMM3, XMM0)]);
        check_parallel_copy(&[(XMM3, XMM3), (XMM4, XMM5), (XMM5, XMM4), (XMM4, XMM6)]);
        // No step of an XMM copy touches a GPR, the scratch included: half a
        // vector is all a GPR could hold.
        let cycle = [(XMM0, XMM1), (XMM1, XMM2), (XMM2, XMM0)];
        for step in sequentialize_copies(&cycle, SCRATCH_GPR) {
            let (a, b) = match step {
                CopyStep::Move(a, b) | CopyStep::Swap(a, b) => (a, b),
            };
            assert!(
                a.is_xmm() && b.is_xmm(),
                "step {step:?} of an XMM cycle names a GPR"
            );
        }
    }

    // ── sequentialize_copies ─────────────────────────────────────────────────

    fn apply_copies(steps: &[CopyStep], state: &mut std::collections::BTreeMap<Reg, u64>) {
        // Apply the steps in order, as the machine would.
        for &step in steps {
            match step {
                CopyStep::Move(src, dst) => {
                    let v = state[&src];
                    state.insert(dst, v);
                }
                CopyStep::Swap(a, b) => {
                    let (va, vb) = (state[&a], state[&b]);
                    state.insert(a, vb);
                    state.insert(b, va);
                }
            }
        }
    }

    fn regs_to_state(pairs: &[(Reg, u64)]) -> std::collections::BTreeMap<Reg, u64> {
        pairs.iter().cloned().collect()
    }

    #[test]
    fn sequentialize_no_conflict() {
        // RAX->RCX, RDX->RSI: no overlap, should work in any order.
        let copies = [(Reg::RAX, Reg::RCX), (Reg::RDX, Reg::RSI)];
        let seq = sequentialize_copies(&copies, Reg::R10);
        let mut state = regs_to_state(&[
            (Reg::RAX, 1),
            (Reg::RDX, 2),
            (Reg::RCX, 99),
            (Reg::RSI, 99),
            (Reg::R10, 0),
        ]);
        apply_copies(&seq, &mut state);
        assert_eq!(state[&Reg::RCX], 1);
        assert_eq!(state[&Reg::RSI], 2);
    }

    #[test]
    fn sequentialize_swap_cycle() {
        // RAX<->RCX swap cycle.
        let copies = [(Reg::RAX, Reg::RCX), (Reg::RCX, Reg::RAX)];
        let seq = sequentialize_copies(&copies, Reg::R10);
        let mut state = regs_to_state(&[(Reg::RAX, 10), (Reg::RCX, 20), (Reg::R10, 0)]);
        apply_copies(&seq, &mut state);
        assert_eq!(state[&Reg::RAX], 20);
        assert_eq!(state[&Reg::RCX], 10);
    }

    #[test]
    fn sequentialize_three_way_cycle() {
        // RAX->RCX->RDX->RAX (three-way rotation).
        let copies = [
            (Reg::RAX, Reg::RCX),
            (Reg::RCX, Reg::RDX),
            (Reg::RDX, Reg::RAX),
        ];
        let seq = sequentialize_copies(&copies, Reg::R10);
        let mut state =
            regs_to_state(&[(Reg::RAX, 1), (Reg::RCX, 2), (Reg::RDX, 3), (Reg::R10, 0)]);
        apply_copies(&seq, &mut state);
        // After rotation: RAX=3, RCX=1, RDX=2
        assert_eq!(state[&Reg::RAX], 3);
        assert_eq!(state[&Reg::RCX], 1);
        assert_eq!(state[&Reg::RDX], 2);
    }

    // ── 8.9 Prologue/epilogue byte output ────────────────────────────────────

    #[test]
    fn prologue_epilogue_bytes() {
        // 3 callee-saved regs (RBX, R12, R13), 32 bytes of spill space, force frame pointer.
        // compute_frame_layout(4 spill slots, [RBX, R12, R13], 0, has_calls=true, frame pointer):
        //   callee_push = 3*8 = 24, raw = 4*8 = 32
        //   misalign = (24+32) % 16 = 56 % 16 = 8 → frame_size = 32+8 = 40
        let callee_saved = [Reg::RBX, Reg::R12, Reg::R13];
        let layout = compute_frame_layout(4, &callee_saved, 0, true, WITH_FRAME_POINTER, 0);
        assert_eq!(layout.frame_size, 40);

        let mut enc = Encoder::new();
        for inst in prologue(&layout).iter().chain(&frame_teardown(&layout)) {
            enc.encode_inst(inst);
        }

        let buf = &enc.buf;

        // Expected prologue bytes:
        //   55                  push rbp
        //   48 89 E5            mov rbp, rsp
        //   53                  push rbx
        //   41 54               push r12
        //   41 55               push r13
        //   48 83 EC 28         sub rsp, 40

        let entry: &[u8] = &[
            0x55, // push rbp
            0x48, 0x89, 0xE5, // mov rbp, rsp
            0x53, // push rbx
            0x41, 0x54, // push r12
            0x41, 0x55, // push r13
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 40
        ];
        assert_eq!(&buf[..entry.len()], entry, "prologue mismatch");

        // Expected epilogue bytes (immediately following):
        //   48 83 C4 28         add rsp, 40
        //   41 5D               pop r13
        //   41 5C               pop r12
        //   5B                  pop rbx
        //   5D                  pop rbp

        let epilogue: &[u8] = &[
            0x48, 0x83, 0xC4, 0x28, // add rsp, 40
            0x41, 0x5D, // pop r13
            0x41, 0x5C, // pop r12
            0x5B, // pop rbx
            0x5D, // pop rbp
        ];
        let ep_start = entry.len();
        assert_eq!(
            &buf[ep_start..ep_start + epilogue.len()],
            epilogue,
            "epilogue mismatch"
        );
        assert_eq!(buf.len(), entry.len() + epilogue.len());
    }

    // ── Frame layout properties (exhaustive over the configuration space) ────

    /// Bytes RSP moves below the caller's RSP by the end of the prologue,
    /// counting the return address the caller's CALL pushed.
    fn prologue_displacement(layout: &FrameLayout) -> u32 {
        let mut d = 8; // return address
        if layout.uses_frame_pointer {
            d += 8; // push rbp
        }
        d += layout.callee_saved.len() as u32 * 8;
        d += layout.frame_size;
        d
    }

    /// Every combination of inputs `compute_frame_layout` can see in practice.
    fn all_layouts() -> impl Iterator<Item = (u32, usize, u32, bool, bool, u32, FrameLayout)> {
        let callee_pool = CALLEE_SAVED;
        (0..12u32).flat_map(move |spill_slots| {
            (0..=callee_pool.len()).flat_map(move |n_callee| {
                (0..6u32).flat_map(move |outgoing_units| {
                    [false, true].into_iter().flat_map(move |has_calls| {
                        [false, true].into_iter().flat_map(move |force_fp| {
                            (0..6u32).map(move |user_slots| {
                                let saved = &callee_pool[..n_callee];
                                let outgoing = outgoing_units * 8;
                                let layout = compute_frame_layout(
                                    spill_slots,
                                    saved,
                                    outgoing,
                                    has_calls,
                                    FrameRules {
                                        frame_pointer: force_fp,
                                        ..Default::default()
                                    },
                                    user_slots,
                                );
                                (
                                    spill_slots,
                                    n_callee,
                                    outgoing,
                                    has_calls,
                                    force_fp,
                                    user_slots,
                                    layout,
                                )
                            })
                        })
                    })
                })
            })
        })
    }

    /// SysV requires RSP to be 16-byte aligned at the point of a CALL. Getting
    /// this wrong crashes inside any callee that uses aligned SSE moves, and
    /// only for some frame shapes, so check the whole space rather than the
    /// handful of shapes the unit tests above happen to cover.
    #[test]
    fn frame_layout_keeps_rsp_aligned_at_calls() {
        for (spills, n_callee, outgoing, has_calls, force_fp, user, layout) in all_layouts() {
            if !has_calls {
                continue; // no CALL in the body: nothing to align for
            }
            let d = prologue_displacement(&layout);
            assert_eq!(
                d % 16,
                0,
                "misaligned RSP at call sites: displacement {d} for spills={spills} \
                 n_callee={n_callee} outgoing={outgoing} force_fp={force_fp} user={user}"
            );
        }
    }

    /// The frame must actually hold what it is supposed to hold: the spill area
    /// plus outgoing argument space.
    #[test]
    fn frame_layout_reserves_enough_space() {
        for (spills, n_callee, outgoing, has_calls, force_fp, user, layout) in all_layouts() {
            if layout.is_leaf || layout.use_red_zone {
                assert_eq!(
                    layout.frame_size, 0,
                    "leaf/red-zone frames must not allocate: spills={spills} user={user}"
                );
                continue;
            }
            let needed = (spills + user) * 8 + outgoing;
            assert!(
                layout.frame_size >= needed,
                "frame_size {} < needed {needed} for spills={spills} n_callee={n_callee} \
                 outgoing={outgoing} has_calls={has_calls} force_fp={force_fp} user={user}",
                layout.frame_size
            );
        }
    }

    /// Red zone is only legal when nothing shifts RSP: no calls, no pushes, and
    /// it must stay inside the 128 bytes the ABI guarantees.
    #[test]
    fn frame_layout_red_zone_preconditions() {
        for (spills, n_callee, _outgoing, has_calls, force_fp, user, layout) in all_layouts() {
            if !layout.use_red_zone {
                continue;
            }
            assert!(
                !has_calls,
                "red zone with calls: spills={spills} user={user}"
            );
            assert_eq!(n_callee, 0, "red zone with callee-saved pushes");
            assert!(!force_fp, "red zone with a frame pointer");
            assert_eq!(layout.frame_size, 0, "red zone must not adjust RSP");
            let depth = -layout.spill_offset;
            assert!(
                depth > 0 && depth <= 128,
                "red-zone spill area {depth} bytes is outside the 128-byte guarantee \
                 (spills={spills} user={user})"
            );
        }
    }

    /// Spill slots must land inside the frame and never collide with the
    /// outgoing-argument area at the bottom of it.
    #[test]
    fn frame_layout_spill_area_does_not_overlap_outgoing_args() {
        for (spills, n_callee, outgoing, _has_calls, force_fp, user, layout) in all_layouts() {
            let total_slots = spills + user;
            if total_slots == 0
                || layout.is_leaf
                || layout.use_red_zone
                || layout.uses_frame_pointer
            {
                continue; // RSP-relative, in-frame spills are the case at risk
            }
            assert!(
                layout.spill_offset >= outgoing as i32,
                "spill area starts at {} but outgoing args occupy [0, {outgoing}) \
                 (spills={spills} n_callee={n_callee} force_fp={force_fp} user={user})",
                layout.spill_offset
            );
            let top = layout.spill_offset as u32 + total_slots * 8;
            assert!(
                top <= layout.frame_size,
                "spill area ends at {top} but the frame is only {} bytes \
                 (spills={spills} user={user})",
                layout.frame_size
            );
        }
    }
}
