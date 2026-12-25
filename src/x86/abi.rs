//! What each [`CallConv`] says about registers and the stack, and the frame that follows.

use smallvec::SmallVec;

use crate::ir::call_conv::{ArgType, CallConv};
use crate::ir::function::StackSlotData;
use crate::ir::types::Type;
use crate::x86::addr::Addr;
use crate::x86::inst::{MachInst, OpSize, Operand};
use crate::x86::reg::{ALL_REGS, Reg, RegSet};

fn align_up(value: u32, alignment: u32) -> u32 {
    (value + alignment - 1) & !(alignment - 1)
}

// ── 8.1 Calling convention data ───────────────────────────────────────────────

pub const GPR_RETURN_REG: Reg = Reg::RAX;
/// Second GPR return register for 128-bit integer returns.
pub const GPR_RETURN_REG2: Reg = Reg::RDX;
pub const FP_RETURN_REG: Reg = Reg::XMM0;
pub const FP_RETURN_REG2: Reg = Reg::XMM1;

/// Returns the register each returned value is in, of one or two (System V AMD64 ABI 3.2.3):
/// the integers take RAX and then RDX, the floats XMM0 and then XMM1.
pub fn return_regs(tys: &[Type]) -> SmallVec<[Reg; 2]> {
    let mut ints = [GPR_RETURN_REG, GPR_RETURN_REG2].into_iter();
    let mut floats = [FP_RETURN_REG, FP_RETURN_REG2].into_iter();
    let next = |ty: &Type| match ty.is_float() {
        true => floats.next(),
        false => ints.next(),
    };
    let regs: Option<_> = tys.iter().map(next).collect();
    regs.expect("`check_signature` admits two values at most")
}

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

/// Where the address of a callee goes when it is in a register that the call's arguments
/// overwrite. No convention passes an argument there or has it preserved.
pub const CALLEE_GPR: Reg = Reg::R10;

/// Every register a value can cross a call in, or be lost in.
const ALL_BUT_RSP: RegSet = RegSet::of(&ALL_REGS).difference(RegSet::of(&[Reg::RSP]));

/// Where the conventions differ. Those of calls return as `return_regs` says, and want RSP a
/// multiple of 16 at the call.
impl CallConv {
    /// The registers the first integer arguments go in.
    pub fn int_args(self) -> &'static [Reg] {
        match self {
            CallConv::SysV => &[Reg::RDI, Reg::RSI, Reg::RDX, Reg::RCX, Reg::R8, Reg::R9],
            CallConv::Win64 => &[Reg::RCX, Reg::RDX, Reg::R8, Reg::R9],
            CallConv::Interrupt { .. } => &[],
        }
    }

    /// The registers the first floating-point arguments go in.
    pub fn float_args(self) -> &'static [Reg] {
        const FIRST: [Reg; 8] = [
            Reg::XMM0,
            Reg::XMM1,
            Reg::XMM2,
            Reg::XMM3,
            Reg::XMM4,
            Reg::XMM5,
            Reg::XMM6,
            Reg::XMM7,
        ];
        match self {
            CallConv::SysV => &FIRST,
            CallConv::Win64 => &FIRST[..4],
            CallConv::Interrupt { .. } => &[],
        }
    }

    /// The registers a function hands back as it found them, RSP apart.
    pub const fn callee_saved(self) -> RegSet {
        const BOTH: RegSet =
            RegSet::of(&[Reg::RBX, Reg::RBP, Reg::R12, Reg::R13, Reg::R14, Reg::R15]);
        const WIN64: RegSet = RegSet::of(&[
            Reg::RSI,
            Reg::RDI,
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
        ]);
        match self {
            CallConv::SysV => BOTH,
            CallConv::Win64 => BOTH.union(WIN64),
            CallConv::Interrupt { .. } => ALL_BUT_RSP,
        }
    }

    /// The registers a function has to give back, where `sse` says whether it and what it
    /// calls use SSE registers at all.
    pub fn gives_back(self, sse: bool) -> RegSet {
        let all = self.callee_saved();
        if sse {
            all
        } else {
            all.iter().filter(|reg| !reg.is_xmm()).collect()
        }
    }

    /// How far RSP is below the canonical frame address when the function's first instruction
    /// runs. The word under that address is the one execution goes back to.
    pub const fn entry_depth(self) -> i32 {
        match self {
            CallConv::SysV | CallConv::Win64 | CallConv::Interrupt { error_code: false } => 8,
            CallConv::Interrupt { error_code: true } => 16,
        }
    }

    /// Bytes the prologue moves RSP by before anything else, to have it 8 past a multiple
    /// of 16 as a call leaves it. The processor aligns RSP before it pushes the five words of
    /// an interrupt, and an error code is a sixth.
    pub const fn entry_padding(self) -> i32 {
        self.entry_depth() - 8
    }

    /// The registers a call may overwrite.
    pub const fn caller_saved(self) -> RegSet {
        ALL_BUT_RSP.difference(self.callee_saved())
    }

    /// Bytes the caller leaves free above the return address, below any stack
    /// arguments, for the callee to use as it likes.
    pub const fn shadow_space(self) -> i32 {
        match self {
            CallConv::SysV => 0,
            CallConv::Win64 => 32,
            CallConv::Interrupt { .. } => 0,
        }
    }

    /// Whether what is below RSP survives a signal or an interrupt, 128 bytes of it.
    pub const fn has_red_zone(self) -> bool {
        matches!(self, CallConv::SysV)
    }

    /// Where the arguments of a call go.
    ///
    /// SysV gives out its integer and its floating-point registers separately. Win64
    /// has four positions, each with a register of either kind. The arguments left
    /// over are on the stack, eight bytes each, and among them the copies.
    ///
    /// An interrupt's are where the processor pushed them.
    ///
    /// Every type must classify, which `check_signature` establishes at entry.
    pub fn assign_args(self, param_types: &[ArgType]) -> Vec<ArgLoc> {
        if let CallConv::Interrupt { .. } = self {
            let pushed = [
                ArgLoc::Address { offset: -8 },
                ArgLoc::Stack { offset: -16 },
            ];
            return pushed.into_iter().take(param_types.len()).collect();
        }
        let (mut ints, mut floats) = (0, 0);
        let mut stack_offset = self.shadow_space();
        let place = |(position, arg): (usize, &ArgType)| {
            let ty = match arg {
                ArgType::Value(ty) => ty,
                ArgType::Copy { bytes } => {
                    let offset = stack_offset;
                    stack_offset += *bytes as i32;
                    return ArgLoc::Address { offset };
                }
            };
            let class = classify(ty).unwrap_or_else(|why| {
                panic!("assign_args: {why}; check_signature admits no {ty:?}")
            });
            let (regs, used) = match class {
                AbiClass::Integer => (self.int_args(), &mut ints),
                AbiClass::Sse => (self.float_args(), &mut floats),
            };
            let index = match self {
                CallConv::SysV | CallConv::Interrupt { .. } => *used,
                CallConv::Win64 => position,
            };
            if let Some(&reg) = regs.get(index) {
                *used += 1;
                return ArgLoc::Reg(reg);
            }
            let offset = stack_offset;
            stack_offset += 8;
            ArgLoc::Stack { offset }
        };
        param_types.iter().enumerate().map(place).collect()
    }

    /// The words of the arguments a caller passes on the stack.
    pub fn stack_words(self, param_types: &[ArgType]) -> i32 {
        let locs = self.assign_args(param_types);
        param_types.iter().zip(&locs).map(stack_words).sum()
    }

    /// Bytes RSP moves for a call with stack arguments, and 0 for one without.
    ///
    /// These are the arguments, the shadow space under them, and padding that keeps
    /// `RSP % 16 == 0` at the `call`. The setup and the cleanup after the `call` both
    /// take the number from here, since they have to move RSP by the same amount. A
    /// call without stack arguments uses the shadow space the frame holds.
    pub fn stack_arg_bytes(self, param_types: &[ArgType]) -> i32 {
        match self.stack_words(param_types) {
            0 => 0,
            pushed => (pushed + pushed % 2) * 8 + self.shadow_space(),
        }
    }
}

// ── 8.2 Argument assignment ───────────────────────────────────────────────────

/// Where a single function argument is passed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArgLoc {
    Reg(Reg),
    /// Offset from RSP at the call site (before CALL pushes the return address), which is the
    /// canonical frame address.
    Stack {
        offset: i32,
    },
    /// The argument is the address at this offset, which nothing holds until it is computed.
    Address {
        offset: i32,
    },
}

/// How many eightbytes of the stack an argument at `loc` takes.
fn stack_words((arg, loc): (&ArgType, &ArgLoc)) -> i32 {
    match (arg, loc) {
        (ArgType::Copy { bytes }, _) => *bytes as i32 / 8,
        (_, ArgLoc::Stack { .. }) => 1,
        _ => 0,
    }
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
        Type::V128 | Type::V256 => Err("a vector cannot be passed or returned by value".into()),
        Type::Flags => Err("a flags value cannot be passed or returned".into()),
        Type::Pair(..) => Err("a pair cannot be passed or returned as one value".into()),
    }
}

/// The largest copy an argument can be: a call pushes it eight bytes at a time.
const MAX_COPY: u32 = 1 << 16;

/// Check that a signature is one this backend can call or be called with:
/// every parameter and returned value classifies, and no more values are returned than
/// the convention has registers for.
///
/// `compile` runs this on the function's own signature and on every call it
/// makes, so everything past it, [`CallConv::assign_args`] first, may assume it holds.
pub fn check_signature(
    conv: CallConv,
    param_types: &[ArgType],
    return_types: &[Type],
) -> Result<(), String> {
    for (i, arg) in param_types.iter().enumerate() {
        let refused = |why: String| format!("parameter {i} ({arg:?}): {why}");
        match arg {
            ArgType::Value(ty) => {
                classify(ty).map_err(refused)?;
            }
            ArgType::Copy { bytes } if !bytes.is_multiple_of(8) || *bytes > MAX_COPY => {
                let why = format!("a copy is a multiple of 8 bytes, at most {MAX_COPY}");
                return Err(refused(why));
            }
            ArgType::Copy { .. } if conv != CallConv::SysV => {
                return Err(refused(format!("{conv:?} passes no copies on the stack")));
            }
            ArgType::Copy { .. } => {}
        }
    }
    let most = match conv {
        CallConv::SysV => 2,
        CallConv::Win64 | CallConv::Interrupt { .. } => 1,
    };
    if return_types.len() > most {
        return Err(format!(
            "{} return values; {conv:?} has registers for {most}",
            return_types.len()
        ));
    }
    for ty in return_types {
        classify(ty).map_err(|why| format!("return value ({ty:?}): {why}"))?;
    }
    Ok(())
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
    /// Offset from `spill_base` to each of the function's own stack slots.
    pub user_slots: Vec<i32>,
    /// The convention the function was called by.
    pub conv: CallConv,
    /// The registers the function has to give back.
    pub gives_back: RegSet,
    /// The callee-saved general registers the function overwrites, which it pushes.
    pub callee_saved: Vec<Reg>,
    /// The callee-saved XMM registers it overwrites, and where in the frame each is kept.
    pub saved_xmm: Vec<(Reg, Addr)>,
    pub uses_frame_pointer: bool,
    /// Whether RSP can be lower in the body than the prologue left it.
    pub moves_stack: bool,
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
        pushed + self.conv.entry_depth() + self.conv.entry_padding()
    }
}

/// What a frame has to have or do without, whatever the function needs.
#[derive(Debug, Clone, Copy)]
pub struct FrameRules {
    /// RBP points at the caller's.
    pub frame_pointer: bool,
    /// The 128 bytes below RSP are the function's to use (System V ABI, section 3.2.2),
    /// where its convention has them at all.
    pub red_zone: bool,
    /// The function and what it calls may use SSE registers.
    pub sse: bool,
    pub conv: CallConv,
    /// RSP moves while the function runs, which takes a frame pointer.
    pub moves_stack: bool,
}

impl Default for FrameRules {
    fn default() -> Self {
        FrameRules {
            frame_pointer: false,
            red_zone: true,
            sse: true,
            conv: CallConv::SysV,
            moves_stack: false,
        }
    }
}

/// RSP is a multiple of this at a call, which is as far as a slot in the frame can be
/// aligned (System V ABI, section 3.2.2).
pub const STACK_ALIGN: u32 = 16;

/// Whether `slot` starts at a multiple of 16: where it asks to, and where it has 16 bytes or
/// more, as the System V ABI says of arrays (section 3.1.2). An access of 16 bytes then never
/// crosses a cache line.
fn is_wide(slot: &StackSlotData) -> bool {
    slot.align > 8 || slot.size >= STACK_ALIGN
}

/// Where each of `slots` starts, in 8-byte words from an area that starts at a multiple of
/// 16 and holds `before` words already, and the words of the whole area. The wide ones come
/// first, so that one word at most is left empty between them and what is before.
fn place_slots(slots: &[StackSlotData], before: u32) -> (Vec<u32>, u32) {
    let mut starts = vec![0; slots.len()];
    let mut end = before;
    for wide in [true, false] {
        for (start, slot) in starts.iter_mut().zip(slots) {
            if is_wide(slot) == wide {
                *start = if wide { end.next_multiple_of(2) } else { end };
                end = *start + slot.size.div_ceil(8);
            }
        }
    }
    (starts, end)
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
    user_stack_slots: &[StackSlotData],
) -> FrameLayout {
    let (xmms, pushed): (Vec<Reg>, Vec<Reg>) =
        callee_saved_used.iter().partition(|reg| reg.is_xmm());
    // The allocator's spill slots, above them the user's, and above those two slots
    // for each XMM register to give back.
    let (user_slots, value_slots) = place_slots(user_stack_slots, spill_slots);
    let total_slots = value_slots + 2 * xmms.len() as u32;
    let uses_frame_pointer = rules.frame_pointer;
    let n_callee = pushed.len() as u32;
    // A wide slot needs the area below it to start at a multiple of 16.
    let has_wide = user_stack_slots.iter().any(is_wide);
    assert!(
        rules.frame_pointer || !rules.moves_stack,
        "no way back to the frame"
    );
    let outgoing_arg_space = if has_wide || rules.moves_stack {
        align_up(outgoing_arg_space, STACK_ALIGN)
    } else {
        outgoing_arg_space
    };

    // Leaf: no calls, no callee-saved, no spills (including user stack slots).
    // A leaf has no prologue, so a forced frame pointer makes it something else.
    let is_leaf =
        !has_calls && !uses_frame_pointer && callee_saved_used.is_empty() && total_slots == 0;

    // Red zone: usable only for leaf-like functions (no calls, no callee-saved pushed).
    // We must not push callee-saved regs when using the red zone because the ABI guarantees
    // only the 128 bytes *below* the current RSP, and any push would shift RSP.
    // RSP is 8 past a multiple of 16 there.
    let red_zone_slots = total_slots + u32::from(has_wide && total_slots.is_multiple_of(2));
    let use_red_zone = rules.red_zone
        && rules.conv.has_red_zone()
        && !has_calls
        && callee_saved_used.is_empty()
        && !uses_frame_pointer
        && total_slots > 0
        && red_zone_slots * 8 <= 128;

    let (frame_size, spill_offset) = if is_leaf {
        // Nothing needed: no frame allocated, no spill area.
        (0, 0)
    } else if use_red_zone {
        // No RSP adjustment. Spill slots live in the red zone below RSP.
        // Layout: slot 0 at [RSP - N*8], slot 1 at [RSP - N*8 + 8], ...
        //         slot N-1 at [RSP - 8]. All fit within the 128-byte red zone.
        (0, -(red_zone_slots as i32 * 8))
    } else if uses_frame_pointer {
        // With frame pointer: push rbp shifts RSP to RSP % 16 == 0.
        // Each callee-saved push shifts RSP by 8.
        // We need (callee_push_bytes + frame_size) % 16 == 0.
        // RBP is a multiple of 16.
        let odd = !(n_callee + total_slots).is_multiple_of(2);
        let total_slots = total_slots + u32::from(has_wide && odd);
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

    let saved_xmm = xmms.into_iter().zip(0..).map(|(reg, i)| {
        let disp = spill_offset + (value_slots as i32 + 2 * i) * 8;
        (reg, Addr::new(Some(spill_base), None, 1, disp))
    });
    FrameLayout {
        frame_size,
        spill_offset,
        user_slots: user_slots
            .into_iter()
            .map(|word| spill_offset + word as i32 * 8)
            .collect(),
        conv: rules.conv,
        gives_back: rules.conv.gives_back(rules.sse),
        callee_saved: pushed,
        saved_xmm: saved_xmm.collect(),
        uses_frame_pointer,
        moves_stack: rules.moves_stack,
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
///   cld; sub rsp, 8         (only for an interrupt, the second only with an error code)
///   push rbp; mov rbp, rsp  (only if `uses_frame_pointer`)
///   push `<callee-saved>`…    (in declaration order)
///   sub rsp, frame_size     (if non-zero and not using red zone)
///   movdqu [frame], `<callee-saved XMM>`…
pub fn prologue(layout: &FrameLayout) -> Vec<MachInst> {
    let mut insts = Vec::new();
    if layout.is_leaf {
        return insts;
    }
    let push = |r| MachInst::Push {
        src: Operand::Reg(r),
    };
    if let CallConv::Interrupt { .. } = layout.conv {
        // What was interrupted may have set it, and calls have it clear (System V ABI,
        // section 3.2.1). `iretq` puts it back.
        insts.push(MachInst::Cld);
    }
    let padding = layout.conv.entry_padding();
    if padding > 0 {
        insts.push(MachInst::SubRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: padding,
        });
    }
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
    insts.extend(
        layout
            .saved_xmm
            .iter()
            .cloned()
            .map(|(reg, addr)| MachInst::MovdquMR {
                addr,
                src: Operand::Reg(reg),
            }),
    );
    insts
}

// ── 8.5 Epilogue ──────────────────────────────────────────────────────────────

/// What a function runs before it leaves by a `ret` or a tail call: RSP and the
/// callee-saved registers back as the caller had them.
///
///   movdqu `<callee-saved XMM>`, [frame]…
///   lea rsp, [rbp - …]    (only if RSP moved, to where the prologue left it)
///   add rsp, frame_size   (if non-zero and not using red zone)
///   pop `<callee-saved>`…   (reverse order)
///   pop rbp               (only if `uses_frame_pointer`)
///   add rsp, 16           (only for an interrupt with an error code, which it drops)
///
/// Both ways out use this one list, since they must move RSP by the same amount. A
/// tail call that tore down a different number of bytes than a return would leave
/// the callee reading its return address from the wrong place.
pub fn frame_teardown(layout: &FrameLayout) -> Vec<MachInst> {
    let mut insts = Vec::new();
    if layout.is_leaf {
        return insts;
    }
    insts.extend(
        layout
            .saved_xmm
            .iter()
            .cloned()
            .map(|(reg, addr)| MachInst::MovdquRM {
                dst: Operand::Reg(reg),
                addr,
            }),
    );
    if layout.moves_stack {
        let below = layout.callee_saved.len() as i32 * 8 + layout.frame_size as i32;
        insts.push(MachInst::Lea {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            addr: Addr::new(Some(Reg::RBP), None, 1, -below),
        });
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
    // To the address the function goes back to.
    let above = layout.conv.entry_depth() + layout.conv.entry_padding() - 8;
    if above > 0 {
        insts.push(MachInst::AddRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: above,
        });
    }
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
/// `address` is a copy to make with those of the arguments, of the address to call.
///
/// A register-position argument given as [`ArgSrc::Mem`] is a bug in the caller
/// rather than a shape to handle: the allocator is what decides where a value
/// lives, and it is told that those positions need a register.
pub fn setup_call_args(
    conv: CallConv,
    arg_types: &[ArgType],
    arg_srcs: &[ArgSrc],
    address: Option<(Reg, Reg)>,
    temp: Reg,
) -> Vec<MachInst> {
    assert_eq!(arg_types.len(), arg_srcs.len());

    let locs = conv.assign_args(arg_types);
    let mut insts: Vec<MachInst> = Vec::new();

    // The stack arguments are pushed from the last to the first, before the register
    // copies: those write registers a stack argument can be in.
    let words: i32 = arg_types.iter().zip(&locs).map(stack_words).sum();
    let in_stack = arg_types.iter().zip(&locs).zip(arg_srcs);
    let in_stack = in_stack.filter(|&((arg, loc), _)| stack_words((arg, loc)) > 0);

    // RSP has to be a multiple of 16 at the `call`. The pad goes above the arguments, whose
    // offsets from RSP at the call are the ones the callee reads.
    let pad = (words % 2) * 8;
    if pad > 0 {
        insts.push(MachInst::SubRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: pad,
        });
    }
    let shadow = if words == 0 { 0 } else { conv.shadow_space() };

    // How far RSP is below where the allocator measured frame displacements from. An
    // address off RBP does not move.
    let mut rsp_moved = pad;
    let moved_by = |mut addr: Addr, rsp_moved: i32| {
        if addr.base == Some(Reg::RSP) {
            addr.disp += rsp_moved;
        }
        addr
    };
    let load = |addr| MachInst::MovRM {
        size: OpSize::S64,
        dst: Operand::Reg(temp),
        addr,
    };
    for ((arg, _), src) in in_stack.rev() {
        let ArgType::Copy { bytes } = *arg else {
            match src.clone() {
                // `push` takes no XMM register.
                ArgSrc::Reg(r) if r.is_xmm() => insts.extend([
                    MachInst::MovqFromXmm {
                        dst: Operand::Reg(temp),
                        src: Operand::Reg(r),
                    },
                    MachInst::Push {
                        src: Operand::Reg(temp),
                    },
                ]),
                ArgSrc::Reg(r) => insts.push(MachInst::Push {
                    src: Operand::Reg(r),
                }),
                ArgSrc::Mem(addr) => insts.extend([
                    load(moved_by(addr, rsp_moved)),
                    MachInst::Push {
                        src: Operand::Reg(temp),
                    },
                ]),
            }
            rsp_moved += 8;
            continue;
        };
        let from = match src.clone() {
            ArgSrc::Reg(r) => r,
            ArgSrc::Mem(addr) => {
                insts.push(load(moved_by(addr, rsp_moved)));
                temp
            }
        };
        insts.extend((0..bytes as i32 / 8).rev().map(|word| MachInst::PushM {
            addr: Addr::new(Some(from), None, 1, word * 8),
        }));
        rsp_moved += bytes as i32;
    }
    if shadow > 0 {
        insts.push(MachInst::SubRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: shadow,
        });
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
            Some((src, dst))
        })
        .chain(address)
        .filter(|(src, dst)| src != dst)
        .collect();

    // Sequentialize register copies to handle cycles.
    // S64 is intentional: the caller is responsible for
    // zero/sign-extending sub-word values to fill the full 64-bit register before
    // the call. Using S64 here avoids partial register writes.
    for step in sequentialize_copies(&reg_copies, temp) {
        insts.extend(crate::emit::phi_elim::copy_step_insts(step, OpSize::S64));
    }

    insts
}

/// Moves the stack arguments [`setup_call_args`] pushed to where the function's own came in,
/// for a callee that is jumped to, and takes them off the stack.
///
/// They were all read before the first is written, so one may be computed from an argument
/// that another replaces. `temp` holds no argument.
pub fn stack_args_over_own(
    conv: CallConv,
    arg_types: &[ArgType],
    frame: &FrameLayout,
    temp: Reg,
) -> Vec<MachInst> {
    let words = conv.stack_words(arg_types);
    if words == 0 {
        return Vec::new();
    }
    let shadow = conv.shadow_space();
    let pushed = shadow + (words + words % 2) * 8;
    let (base, own) = if frame.uses_frame_pointer {
        (Reg::RBP, frame.cfa_offset())
    } else {
        (Reg::RSP, frame.cfa_offset() + pushed)
    };
    let temp = Operand::Reg(temp);
    let mut insts = Vec::new();
    for word in 0..words {
        let at = shadow + word * 8;
        insts.push(MachInst::MovRM {
            size: OpSize::S64,
            dst: temp.clone(),
            addr: Addr::new(Some(Reg::RSP), None, 1, at),
        });
        insts.push(MachInst::MovMR {
            size: OpSize::S64,
            addr: Addr::new(Some(base), None, 1, own + at),
            src: temp.clone(),
        });
    }
    insts.push(MachInst::AddRI {
        size: OpSize::S64,
        dst: Operand::Reg(Reg::RSP),
        imm: pushed,
    });
    insts
}

// ── 8.8 Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;
    use crate::x86::encode::Encoder;

    // ── assign_args ──────────────────────────────────────────────────────────

    fn locations(conv: CallConv, types: &[Type]) -> Vec<ArgLoc> {
        let args: Vec<ArgType> = types.iter().cloned().map(ArgType::Value).collect();
        conv.assign_args(&args)
    }

    #[test]
    fn assign_args_three_i64() {
        let locs = locations(CallConv::SysV, &[Type::I64, Type::I64, Type::I64]);
        assert_eq!(locs[0], ArgLoc::Reg(Reg::RDI));
        assert_eq!(locs[1], ArgLoc::Reg(Reg::RSI));
        assert_eq!(locs[2], ArgLoc::Reg(Reg::RDX));
    }

    #[test]
    fn assign_args_eight_i64_two_on_stack() {
        let types = vec![Type::I64; 8];
        let locs = locations(CallConv::SysV, &types);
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
        let locs = locations(CallConv::SysV, &types);
        assert_eq!(locs[0], ArgLoc::Reg(Reg::RDI));
        assert_eq!(locs[1], ArgLoc::Reg(Reg::XMM0));
        assert_eq!(locs[2], ArgLoc::Reg(Reg::RSI));
        assert_eq!(locs[3], ArgLoc::Reg(Reg::XMM1));
    }

    #[test]
    fn a_copy_is_on_the_stack_and_takes_no_register() {
        let int = || ArgType::Value(Type::I64);
        let copy = |bytes| ArgType::Copy { bytes };
        let mut args = vec![copy(24), int(), copy(16)];
        args.extend(vec![int(); 6]);
        let locs = CallConv::SysV.assign_args(&args);
        assert_eq!(locs[0], ArgLoc::Address { offset: 0 });
        assert_eq!(locs[1], ArgLoc::Reg(Reg::RDI));
        assert_eq!(locs[2], ArgLoc::Address { offset: 24 });
        assert_eq!(locs[7], ArgLoc::Reg(Reg::R9));
        assert_eq!(locs[8], ArgLoc::Stack { offset: 40 });
        assert_eq!(CallConv::SysV.stack_arg_bytes(&args), 48);
        assert_eq!(CallConv::SysV.stack_arg_bytes(&args[..2]), 32);
    }

    #[test]
    fn copies_the_convention_cannot_pass_are_refused() {
        let refused = |conv, bytes| check_signature(conv, &[ArgType::Copy { bytes }], &[]).is_err();
        assert!(!refused(CallConv::SysV, 24));
        assert!(refused(CallConv::SysV, 20));
        assert!(refused(CallConv::SysV, MAX_COPY + 8));
        assert!(refused(CallConv::Win64, 24));
    }

    // ── compute_frame_layout ─────────────────────────────────────────────────

    #[test]
    fn frame_layout_no_spills_no_callee_saved() {
        // No calls, no spills, no callee-saved: leaf function, frame_size == 0.
        let layout = compute_frame_layout(0, &[], 0, false, FrameRules::default(), &[]);
        assert_eq!(layout.frame_size, 0);
        assert!(layout.callee_saved.is_empty());
        assert!(layout.is_leaf);
    }

    #[test]
    fn frame_layout_two_spill_slots_with_fp() {
        // Force frame pointer. 2 spill slots = 16 bytes. After push RBP (RSP%16==0),
        // 0 callee-saved pushes. 16 bytes is already 16-byte aligned.
        let layout = compute_frame_layout(2, &[], 0, true, WITH_FRAME_POINTER, &[]);
        assert_eq!(layout.frame_size, 16);
        assert!(layout.uses_frame_pointer);
    }

    #[test]
    fn frame_layout_alignment_with_one_callee_saved_with_fp() {
        // Force frame pointer. 1 callee-saved push = 8 bytes (RSP%16 == 8 after push RBP + 1 push).
        // If spill_slots=0, outgoing=0: raw=0, callee_push=8, misalign=8 → pad 8.
        let layout = compute_frame_layout(0, &[Reg::RBX], 0, true, WITH_FRAME_POINTER, &[]);
        assert_eq!(layout.frame_size, 8);
    }

    #[test]
    fn frame_layout_outgoing_arg_space_with_fp() {
        // Force frame pointer. outgoing_arg_space = 16 (two stack args), no spills, no callee-saved.
        // raw=16, callee_push=0, misalign=0 → frame_size=16.
        let layout = compute_frame_layout(0, &[], 16, true, WITH_FRAME_POINTER, &[]);
        assert_eq!(layout.frame_size, 16);
    }

    #[test]
    fn frame_layout_spill_offset_with_fp() {
        // Force frame pointer. 3 spill slots, no callee-saved.
        // spill_offset = -(0 + 3)*8 = -24.
        let layout = compute_frame_layout(3, &[], 0, true, WITH_FRAME_POINTER, &[]);
        assert_eq!(layout.spill_offset, -24);
        assert!(layout.uses_frame_pointer);
    }

    #[test]
    fn frame_layout_leaf_no_prologue() {
        // No calls, no spills, no callee-saved: pure leaf.
        let layout = compute_frame_layout(0, &[], 0, false, FrameRules::default(), &[]);
        assert!(layout.is_leaf);
        assert!(!layout.uses_frame_pointer);
        assert_eq!(layout.frame_size, 0);
        assert!(!layout.use_red_zone);
    }

    const WITH_FRAME_POINTER: FrameRules = FrameRules {
        frame_pointer: true,
        red_zone: true,
        sse: true,
        conv: CallConv::SysV,
        moves_stack: false,
    };

    #[test]
    fn win64_arguments_take_the_register_of_their_position() {
        let (i, f) = (Type::I64, Type::F64);
        let types = [i.clone(), f.clone(), i.clone(), f.clone(), i, f];
        assert_eq!(
            locations(CallConv::Win64, &types),
            [
                ArgLoc::Reg(Reg::RCX),
                ArgLoc::Reg(Reg::XMM1),
                ArgLoc::Reg(Reg::R8),
                ArgLoc::Reg(Reg::XMM3),
                ArgLoc::Stack { offset: 32 },
                ArgLoc::Stack { offset: 40 },
            ]
        );
    }

    #[test]
    fn win64_stack_arguments_sit_above_the_shadow_space() {
        let bytes = |n| CallConv::Win64.stack_arg_bytes(&vec![Type::I64.into(); n]);
        assert_eq!([bytes(4), bytes(5), bytes(6), bytes(7)], [0, 48, 48, 64]);
    }

    #[test]
    fn every_register_but_rsp_is_saved_by_one_side() {
        for conv in [CallConv::SysV, CallConv::Win64] {
            let (caller, callee) = (conv.caller_saved(), conv.callee_saved());
            assert_eq!(caller.len() + callee.len(), 31);
            assert!(!caller.union(callee).contains(Reg::RSP));
            let args = conv.int_args().iter().chain(conv.float_args());
            assert!(args.copied().all(|reg| caller.contains(reg)));
        }
    }

    #[test]
    fn saved_xmm_registers_have_the_top_of_the_frame() {
        let saved = [Reg::RBX, Reg::XMM6, Reg::XMM7];
        let rules = FrameRules {
            conv: CallConv::Win64,
            ..Default::default()
        };
        let layout = compute_frame_layout(3, &saved, 32, true, rules, &[slot(8)]);
        assert_eq!(layout.callee_saved, [Reg::RBX]);
        assert_eq!(layout.spill_offset, 32);
        let at = |disp| Addr::new(Some(Reg::RSP), None, 1, disp);
        // Above the shadow space and four slots of values.
        assert_eq!(layout.saved_xmm, [(Reg::XMM6, at(64)), (Reg::XMM7, at(80))]);
        assert_eq!(layout.frame_size, 96);
    }

    /// A leaf with one saved register or one slot would have it below RSP.
    #[test]
    fn win64_has_no_red_zone() {
        let rules = FrameRules {
            conv: CallConv::Win64,
            ..Default::default()
        };
        let layout = compute_frame_layout(2, &[], 0, false, rules, &[]);
        assert!(!layout.use_red_zone);
        assert!(layout.frame_size > 0);
    }

    #[test]
    fn frame_layout_without_red_zone_moves_rsp() {
        let rules = FrameRules {
            red_zone: false,
            ..Default::default()
        };
        let layout = compute_frame_layout(2, &[], 0, false, rules, &[]);
        assert!(!layout.use_red_zone);
        assert_eq!(layout.spill_offset, 0);
        assert_eq!(layout.frame_size, 24);
    }

    #[test]
    fn frame_layout_red_zone_eligible() {
        // No calls, 2 spill slots, no callee-saved: use red zone.
        // slot 0 at [RSP - 2*8] = [RSP - 16], slot 1 at [RSP - 8].
        let layout = compute_frame_layout(2, &[], 0, false, FrameRules::default(), &[]);
        assert!(layout.use_red_zone);
        assert!(!layout.is_leaf);
        assert_eq!(layout.frame_size, 0);
        assert_eq!(layout.spill_offset, -16); // -(2 * 8)
        assert_eq!(layout.spill_base, Reg::RSP);
    }

    #[test]
    fn frame_layout_red_zone_ineligible_has_calls() {
        // Has calls: red zone must not be used.
        let layout = compute_frame_layout(2, &[], 0, true, FrameRules::default(), &[]);
        assert!(!layout.use_red_zone);
    }

    #[test]
    fn frame_layout_red_zone_ineligible_too_many_spills() {
        // 17 spill slots * 8 = 136 bytes > 128: red zone ineligible.
        let layout = compute_frame_layout(17, &[], 0, false, FrameRules::default(), &[]);
        assert!(!layout.use_red_zone);
    }

    #[test]
    fn frame_layout_red_zone_ineligible_callee_saved() {
        // Has callee-saved registers: red zone must not be used.
        let layout = compute_frame_layout(2, &[Reg::RBX], 0, false, FrameRules::default(), &[]);
        assert!(!layout.use_red_zone);
    }

    #[test]
    fn frame_layout_no_fp_alignment() {
        // Without frame pointer, has_calls=true, 0 spills, 1 callee-saved (RBX).
        // On entry RSP%16==8. total_pushed_before_sub = 8 + 8 = 16. raw=0. misalign=0. frame_size=0.
        let layout = compute_frame_layout(0, &[Reg::RBX], 0, true, FrameRules::default(), &[]);
        assert!(!layout.uses_frame_pointer);
        assert_eq!(layout.frame_size, 0);
        assert_eq!(layout.spill_base, Reg::RSP);
    }

    #[test]
    fn frame_layout_no_fp_spill_offset() {
        // Without frame pointer, has_calls=true, 2 spills, no callee-saved.
        // total_pushed_before_sub = 8. raw=16. misalign=(8+16)%16=8 → frame_size=16+8=24.
        // spill_offset = outgoing_arg_space = 0.
        let layout = compute_frame_layout(2, &[], 0, true, FrameRules::default(), &[]);
        assert!(!layout.uses_frame_pointer);
        assert_eq!(layout.spill_offset, 0);
        assert_eq!(layout.spill_base, Reg::RSP);
        // frame_size: total_pushed=8, raw=16, misalign=24%16=8, frame_size=16+8=24.
        assert_eq!(layout.frame_size, 24);
    }

    #[test]
    fn frame_layout_force_frame_pointer() {
        // force_frame_pointer=true: uses_frame_pointer must be true regardless.
        let layout = compute_frame_layout(0, &[], 0, false, WITH_FRAME_POINTER, &[]);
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
            &[],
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
        let layout = compute_frame_layout(4, &callee_saved, 0, true, WITH_FRAME_POINTER, &[]);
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

    fn slot(size: u32) -> StackSlotData {
        StackSlotData { size, align: 8 }
    }

    /// `count` slots of the function's own, wide and narrow ones mixed.
    fn user_slots_of(count: u32) -> Vec<StackSlotData> {
        let aligned = StackSlotData { size: 8, align: 16 };
        let mixed = [slot(4), slot(8), aligned, slot(24), slot(12), slot(16)];
        mixed.into_iter().take(count as usize).collect()
    }

    /// No two of the function's slots share a byte, or one with the spills, and a wide one
    /// starts at a multiple of 16.
    #[test]
    fn frame_layout_places_user_slots() {
        let callee_pool = [Reg::RBX, Reg::R12, Reg::R13];
        for spills in 0..6 {
            for n_callee in 0..=callee_pool.len() {
                for outgoing in [0, 8, 32] {
                    for (count, frame_pointer) in (1..=6).flat_map(|n| [(n, false), (n, true)]) {
                        let slots = user_slots_of(count);
                        let rules = FrameRules {
                            frame_pointer,
                            ..Default::default()
                        };
                        let saved = &callee_pool[..n_callee];
                        let calls = outgoing > 0;
                        let layout =
                            compute_frame_layout(spills, saved, outgoing, calls, rules, &slots);
                        // From the caller's RSP, a multiple of 16 before the call.
                        let base = -layout.cfa_offset();
                        let mut taken =
                            vec![(layout.spill_offset, layout.spill_offset + spills as i32 * 8)];
                        for (slot, &at) in slots.iter().zip(&layout.user_slots) {
                            assert!(!is_wide(slot) || (base + at) % 16 == 0, "{slot:?} at {at}");
                            taken.push((at, at + slot.size as i32));
                        }
                        taken.sort_unstable();
                        assert!(taken.windows(2).all(|w| w[0].1 <= w[1].0), "{taken:?}");
                        let end = base + taken.last().expect("a slot").1;
                        let kept = 8 + 8 * (n_callee as i32 + i32::from(frame_pointer));
                        assert!(end <= -kept, "{taken:?} reaches the saved registers");
                    }
                }
            }
        }
    }

    /// Every combination of inputs `compute_frame_layout` can see in practice.
    fn all_layouts() -> impl Iterator<Item = (u32, usize, u32, bool, bool, u32, FrameLayout)> {
        let callee_pool = [Reg::RBX, Reg::RBP, Reg::R12, Reg::R13, Reg::R14, Reg::R15];
        (0..12u32).flat_map(move |spill_slots| {
            (0..=callee_pool.len()).flat_map(move |n_callee| {
                (0..6u32).flat_map(move |outgoing_units| {
                    [false, true].into_iter().flat_map(move |has_calls| {
                        [false, true].into_iter().flat_map(move |force_fp| {
                            (0..6u32).map(move |user_slots| {
                                let saved = &callee_pool[..n_callee];
                                let user = &user_slots_of(user_slots);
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
                                    user,
                                );
                                (
                                    spill_slots,
                                    n_callee,
                                    outgoing,
                                    has_calls,
                                    force_fp,
                                    user.iter().map(|s| s.size.div_ceil(8)).sum(),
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
