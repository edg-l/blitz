//! Instructions whose result nothing reads, removed from the final stream.
//!
//! **Why this exists at machine level and not earlier.** Lowering folds an
//! address computation into the addressing mode of the load or store that uses
//! it -- `[base + idx*4]` rather than a separate `lea` -- and it decides that per
//! consumer, at the last possible moment. When every consumer folds, the `lea` is
//! still emitted and nothing reads it. Measured over `bench` and `live` before
//! this pass: 122 of 7801 instructions were a `lea` immediately followed by an
//! instruction naming the same address in its own addressing mode, in every one of
//! the 34 kernels. They sit in loop bodies, so their dynamic weight is far above
//! the 1.56% they are statically.
//!
//! No earlier pass can see them. DCE runs on the CFG before scheduling, the
//! e-graph never sees an effectful op, and the folding that makes the `lea` dead
//! happens after both.
//!
//! **What it will delete, and why the list is short.** Only instructions that
//! compute a value into a register and do nothing else: register-to-register
//! moves, immediate loads, and `lea`. Not arithmetic, because EFLAGS is not a
//! register this liveness models and deleting a flag write that something later
//! reads would be silent and wrong. Not anything touching memory, so nothing has
//! to reason about aliasing or faults. Not a write to RSP or RBP, which the frame
//! layout owns rather than any value.
//!
//! Liveness is a backward dataflow over the CFG recovered from labels and
//! branches, the same recovery [`crate::verify`] uses for its machine-level
//! checks -- shared rather than re-derived, because two recoveries of one CFG that
//! disagree is how a dead-code pass deletes something live.

use crate::ir::call_conv::CallConv;
use std::collections::{BTreeMap, BTreeSet};

use crate::x86::inst::{LabelId, MachInst, OpSize, Operand};
use crate::x86::reg::{Reg, RegSet};

/// Whether this instruction may be removed when its results are dead.
///
/// The question is not "does it write a register" but "is a register write all it
/// does". A `mov` to memory, a call, a branch and an `add` all fail that for
/// different reasons; the last one because it writes EFLAGS, which is not in the
/// liveness below.
///
/// `RSP` is never a value this may drop, and `RBP` is not one either *while the
/// frame pointer is in use* -- there the frame layout owns the register rather
/// than any value, and its writes are structural. With the frame pointer
/// omitted, which is the default, `RBP` is an ordinary allocatable register and
/// excluding it only keeps dead code.
/// What is read once control has left through a `ret`.
#[derive(Clone, Copy)]
pub struct Exit {
    /// The epilogue restores RSP from RBP.
    pub frame_pointer: bool,
    /// The registers the function returns its value in.
    pub returned: RegSet,
}

#[cfg(test)]
impl Exit {
    /// The way out of a function without a frame pointer that returns in `reg`.
    pub fn returning(reg: Reg) -> Self {
        Exit {
            frame_pointer: false,
            returned: [reg].into_iter().collect(),
        }
    }
}

fn is_pure_value_move(inst: &MachInst, frame_pointer: bool) -> bool {
    match inst {
        MachInst::MovRR {
            dst: Operand::Reg(d),
            src: Operand::Reg(_),
            ..
        }
        | MachInst::MovRI {
            dst: Operand::Reg(d),
            ..
        }
        | MachInst::Lea {
            dst: Operand::Reg(d),
            ..
        }
        | MachInst::LeaRipRelative {
            dst: Operand::Reg(d),
            ..
        }
        | MachInst::LoadGotEntry {
            dst: Operand::Reg(d),
            ..
        }
        | MachInst::LoadThreadPointer {
            dst: Operand::Reg(d),
        }
        | MachInst::LeaThreadLocal {
            dst: Operand::Reg(d),
            ..
        }
        | MachInst::LoadThreadOffset {
            dst: Operand::Reg(d),
            ..
        }
        | MachInst::MovsdRR {
            dst: Operand::Reg(d),
            src: Operand::Reg(_),
        }
        | MachInst::MovssRR {
            dst: Operand::Reg(d),
            src: Operand::Reg(_),
        }
        | MachInst::MovapsRR {
            dst: Operand::Reg(d),
            src: Operand::Reg(_),
        } => *d != Reg::RSP && !(frame_pointer && *d == Reg::RBP),
        _ => false,
    }
}

/// Indices into `insts` of instructions that compute a value nothing reads.
///
/// Iterated to a fixpoint: removing one can make the instruction that fed it
/// dead in turn, which is the common case here -- a `lea` feeding a `mov` that
/// feeds nothing.
pub fn dead_value_moves(
    insts: &[MachInst],
    labels: &BTreeMap<LabelId, usize>,
    exit: Exit,
) -> BTreeSet<usize> {
    let mut dead: BTreeSet<usize> = BTreeSet::new();
    loop {
        let found = dead_value_moves_round(insts, labels, &dead, exit);
        if found.is_empty() {
            return dead;
        }
        dead.extend(found);
    }
}

fn dead_value_moves_round(
    insts: &[MachInst],
    labels: &BTreeMap<LabelId, usize>,
    already: &BTreeSet<usize>,
    exit: Exit,
) -> BTreeSet<usize> {
    let leaders = crate::verify::block_leaders(insts, labels);
    let (blocks, succs) = crate::verify::build_cfg(insts, labels, &leaders);

    let live_out = live_out_sets(insts, &blocks, &succs, already, exit);

    let mut found = BTreeSet::new();
    for (block, mut live) in blocks.into_iter().zip(live_out) {
        for i in block.rev() {
            if already.contains(&i) {
                continue;
            }
            let defs = insts[i].defs();
            if is_pure_value_move(&insts[i], exit.frame_pointer)
                && defs.iter().all(|&r| !live.contains(r))
            {
                found.insert(i);
                // Its operands are not read after all, so do not mark them live.
                continue;
            }
            for r in defs {
                live.remove(r);
            }
            live.extend(insts[i].uses());
        }
    }
    found
}

/// The register a zero-extending instruction writes and how many of its low bits
/// can be set. The rest of the 64 are zero.
///
/// A 32-bit destination clears the upper half (Intel SDM vol. 1, 3.4.1.1). `cmov`
/// and the shifts by `cl` are left out: they are the forms with a case that writes
/// nothing, and no kernel needs them. So is a shift by a constant 0.
fn zero_extended_def(inst: &MachInst) -> Option<(Reg, u32)> {
    let (dst, bits) = match inst {
        MachInst::MovzxBR { dst, .. } | MachInst::MovzxBRM { dst, .. } => (dst, 8),
        MachInst::MovzxWR { dst, .. } | MachInst::MovzxWRM { dst, .. } => (dst, 16),
        MachInst::MovRR {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::MovRM {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::MovRI {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Lea {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::AddRR {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::AddRI {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::SubRR {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::SubRI {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::AndRR {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::AndRI {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::OrRR {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::OrRI {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::XorRR {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::XorRI {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Imul2RR {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Imul3RRI {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Bits {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Rorx {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::ShlRI {
            size: OpSize::S32,
            dst,
            imm: 1..32,
        }
        | MachInst::ShrRI {
            size: OpSize::S32,
            dst,
            imm: 1..32,
        }
        | MachInst::SarRI {
            size: OpSize::S32,
            dst,
            imm: 1..32,
        }
        | MachInst::Inc {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Dec {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Neg {
            size: OpSize::S32,
            dst,
            ..
        }
        | MachInst::Not {
            size: OpSize::S32,
            dst,
            ..
        } => (dst, 32),
        _ => return None,
    };
    match dst {
        Operand::Reg(r) => Some((*r, bits)),
        Operand::VReg(_) => None,
    }
}

/// Whether `inst` extends a register onto itself.
///
/// A byte load is `movzx`, because the plain form would leave the upper bits
/// alone. The extension of its result is a node of its own and lowers to a second
/// `movzx`.
pub fn extends_in_place(inst: &MachInst) -> bool {
    match inst {
        MachInst::MovzxBR { dst, src }
        | MachInst::MovzxWR { dst, src }
        | MachInst::MovRR { dst, src, .. } => dst == src,
        _ => false,
    }
}

/// How many low bits of a register can be set, for the registers known to have the rest clear.
type Widths = BTreeMap<Reg, u32>;

/// Takes `width` over `inst`. Returns whether `inst` is a zero extension that clears only bits
/// already clear.
fn widths_after(width: &mut Widths, inst: &MachInst) -> bool {
    let def = zero_extended_def(inst);
    let source = match inst {
        MachInst::MovzxBR { src, .. }
        | MachInst::MovzxWR { src, .. }
        | MachInst::MovRR {
            size: OpSize::S32,
            src,
            ..
        } => Some(src),
        _ => None,
    };
    let known = match source {
        Some(Operand::Reg(r)) => width.get(r).copied(),
        _ => None,
    };
    if let (Some((reg, bits)), Some(known)) = (def, known)
        && known <= bits
    {
        // The copy holds what the source does, which may be narrower than the width it was
        // extended from.
        width.insert(reg, known);
        return true;
    }
    for reg in inst.defs() {
        width.remove(&reg);
    }
    width.extend(def);
    false
}

/// What holds however a block is entered: the registers narrow at the end of every way in, as
/// wide as the widest. A way in not walked yet says nothing against it, and with none walked
/// there is no answer.
fn widths_on_entry(ends: &[Option<Widths>], preds: &[usize]) -> Option<Widths> {
    let mut ends = preds.iter().filter_map(|&p| ends[p].as_ref());
    let mut all = ends.next()?.clone();
    for end in ends {
        all.retain(|reg, bits| {
            end.get(reg).is_some_and(|&other| {
                *bits = other.max(*bits);
                true
            })
        });
    }
    Some(all)
}

/// Indices into `insts` of zero extensions, onto the same register or another,
/// whose source has those bits clear already.
///
/// The value and its extension are often in different blocks: a loop's index is extended where
/// it is read and stepped at the bottom, and the arms of an `if` write what is extended after
/// it. The widths are walked over every way into a block until they settle. They start from
/// "narrow unless a way in says otherwise", which is what lets a loop keep its own.
pub(crate) fn extensions_of_clear_bits(
    insts: &[MachInst],
    labels: &BTreeMap<LabelId, usize>,
) -> BTreeSet<usize> {
    let leaders = crate::verify::block_leaders(insts, labels);
    let (blocks, succs) = crate::verify::build_cfg(insts, labels, &leaders);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (block, succs) in succs.iter().enumerate() {
        for &succ in succs {
            preds[succ].push(block);
        }
    }
    // The caller enters the first block too, and says nothing of any register.
    let on_entry = |ends: &[Option<Widths>], block: usize| match block {
        0 => Some(Widths::new()),
        _ => widths_on_entry(ends, &preds[block]),
    };

    let mut ends: Vec<Option<Widths>> = vec![None; blocks.len()];
    let mut work: BTreeSet<usize> = (0..blocks.len()).collect();
    while let Some(block) = work.pop_first() {
        // It is walked once a way into it is.
        let Some(mut width) = on_entry(&ends, block) else {
            continue;
        };
        for i in blocks[block].clone() {
            widths_after(&mut width, &insts[i]);
        }
        if ends[block].as_ref() != Some(&width) {
            ends[block] = Some(width);
            work.extend(&succs[block]);
        }
    }

    let mut found = BTreeSet::new();
    for (block, range) in blocks.into_iter().enumerate() {
        let Some(mut width) = on_entry(&ends, block) else {
            continue;
        };
        found.extend(range.filter(|&i| widths_after(&mut width, &insts[i])));
    }
    found
}

/// The registers live out of each block, with the instructions in `already`
/// taken as absent.
pub(crate) fn live_out_sets(
    insts: &[MachInst],
    blocks: &[std::ops::Range<usize>],
    succs: &[Vec<usize>],
    already: &BTreeSet<usize>,
    exit: Exit,
) -> Vec<RegSet> {
    // Backward liveness over physical registers. A register is live at a point if
    // some path from there reads it before writing it, so successors are met with
    // union -- the opposite of the intersection the def-before-use check uses,
    // and for the opposite reason: that one asks what is guaranteed, this asks
    // what is possible.
    //
    // What a block reads before writing, and what it writes, do not change while
    // the sets settle.
    let summaries: Vec<(RegSet, RegSet)> = blocks
        .iter()
        .map(|block| {
            let (mut read, mut written) = (RegSet::default(), RegSet::default());
            for i in block.clone().rev().filter(|i| !already.contains(i)) {
                for r in insts[i].defs() {
                    read.remove(r);
                    written.extend([r]);
                }
                read.extend(insts[i].uses());
            }
            (read, written)
        })
        .collect();
    let mut live_out: Vec<RegSet> = blocks
        .iter()
        .zip(succs)
        .map(|(block, succs)| {
            if succs.is_empty() {
                exit_live_out(insts, block, exit)
            } else {
                RegSet::default()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..blocks.len()).rev() {
            let live = succs[b].iter().fold(live_out[b], |live, &s| {
                let (read, written) = summaries[s];
                live.union(read).union(live_out[s].difference(written))
            });
            changed |= live != live_out[b];
            live_out[b] = live;
        }
    }
    live_out
}

/// What is live where control leaves the function.
///
/// **A callee-saved register is not live at a `ret`.** Its value belongs to the
/// caller, and the epilogue restores it with a `pop` that overwrites whatever
/// this function put there -- so a write to one on a path to a `ret` is dead
/// like any other. Marking them live instead is what kept 47 `lea`s alive
/// across `bench` and `live`, every one of them an address the store beside it
/// already folded into its own addressing mode. They sit in loop bodies.
///
/// A caller-saved register is not live either, for the plainer reason that the
/// caller does not expect one back. What is left is the value being returned and
/// `RSP`, which the epilogue reads.
///
/// `RBP` joins them only while the frame pointer is in use, since that is what
/// makes the epilogue read it.
///
/// Any other way of leaving keeps the conservative set. A tail call names the
/// argument registers it reads in its `uses()`, but the callee also inherits
/// every other register's value, a shape this does not model; being wrong in
/// that direction only keeps instructions.
fn exit_live_out(insts: &[MachInst], block: &std::ops::Range<usize>, exit: Exit) -> RegSet {
    let last = block.end.checked_sub(1).and_then(|i| insts.get(i));
    if !matches!(last, Some(MachInst::Ret)) {
        let conv = CallConv::SysV;
        return conv.caller_saved().union(conv.callee_saved());
    }
    let mut live = exit.returned;
    live.extend([Reg::RSP]);
    // `mov rsp, rbp; pop rbp` reads RBP; a plain `pop rbp` does not.
    if exit.frame_pointer {
        live.extend([Reg::RBP]);
    }
    live
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::addr::Addr;
    use crate::x86::inst::OpSize;

    /// `lea dst, [RSP]`, the shape this pass exists to remove.
    fn lea(dst: Reg) -> MachInst {
        MachInst::Lea {
            size: OpSize::S64,
            dst: Operand::Reg(dst),
            addr: Addr::new(Some(Reg::RSP), None, 1, 0),
        }
    }

    /// The second `movzx` goes across a fallthrough. It stays where another path
    /// joins in between or something wrote the register.
    #[test]
    fn a_zero_extension_is_redundant_only_after_one_on_every_path() {
        let rax = || Operand::Reg(Reg::RAX);
        let load = MachInst::MovzxBRM {
            dst: rax(),
            addr: Addr::new(Some(Reg::RDI), None, 1, 0),
        };
        let extend = MachInst::MovzxBR {
            dst: rax(),
            src: rax(),
        };
        let add = MachInst::AddRR {
            size: OpSize::S32,
            dst: rax(),
            src: Operand::Reg(Reg::RCX),
        };
        let back = MachInst::Jmp { target: 1 };
        let run = |insts: &[&MachInst], label_at: usize| {
            let insts: Vec<MachInst> = insts.iter().map(|&i| i.clone()).collect();
            let mut found = extensions_of_clear_bits(&insts, &BTreeMap::from([(1, label_at)]));
            found.retain(|&i| extends_in_place(&insts[i]));
            found
        };
        let ret = MachInst::Ret;
        assert_eq!(run(&[&load, &extend, &ret], 1), BTreeSet::from([1]));
        assert_eq!(run(&[&load, &add, &extend, &ret], 0), BTreeSet::new());
        // The way back passes what the extension leaves, and `add` leaves 32 bits.
        assert_eq!(run(&[&load, &extend, &back], 1), BTreeSet::from([1]));
        assert_eq!(run(&[&load, &extend, &add, &back], 1), BTreeSet::new());
        let wide = MachInst::MovRR {
            size: OpSize::S32,
            dst: rax(),
            src: rax(),
        };
        assert_eq!(run(&[&load, &wide, &add, &back], 1), BTreeSet::from([1]));
    }

    fn dead_in(insts: &[MachInst], frame_pointer: bool) -> BTreeSet<usize> {
        let exit = Exit {
            frame_pointer,
            ..Exit::returning(Reg::RAX)
        };
        dead_value_moves(insts, &BTreeMap::new(), exit)
    }

    /// The value a callee-saved register holds at a `ret` belongs to the caller,
    /// and the epilogue's `pop` is what puts it back -- so writing one on the way
    /// out is dead.
    #[test]
    fn a_callee_saved_write_before_a_ret_is_dead() {
        assert_eq!(
            dead_in(&[lea(Reg::R15), MachInst::Ret], false),
            BTreeSet::from([0])
        );
    }

    /// The return value is the one thing that does survive.
    #[test]
    fn the_return_register_is_live_at_a_ret() {
        assert!(dead_in(&[lea(Reg::RAX), MachInst::Ret], false).is_empty());
        let exit = Exit::returning(Reg::RCX);
        let dead = dead_value_moves(&[lea(Reg::RAX), MachInst::Ret], &BTreeMap::new(), exit);
        assert_eq!(dead, BTreeSet::from([0]));
    }

    /// A tail call reads the argument registers and leaves through the callee,
    /// which is a shape the exit rule does not model: it keeps everything.
    #[test]
    fn a_tail_call_keeps_the_conservative_set() {
        let insts = [
            lea(Reg::R15),
            MachInst::TailCallDirect {
                target: "g".to_string(),
                reads: vec![],
            },
        ];
        assert!(dead_in(&insts, false).is_empty());
    }

    /// A call reads the argument registers it names and no others, so an
    /// address left in RDX before a one-argument call is dead.
    #[test]
    fn a_call_reads_only_its_own_argument_registers() {
        let insts = [
            lea(Reg::RDI),
            lea(Reg::RDX),
            MachInst::CallDirect {
                thread_local: false,
                target: "f".to_string(),
                conv: CallConv::SysV,
                reads: vec![Reg::RDI],
            },
            MachInst::Ret,
        ];
        assert_eq!(dead_in(&insts, false), BTreeSet::from([1]));
    }

    /// With the frame pointer omitted RBP is an ordinary register; with it in
    /// use the frame layout owns the register and no write to it may go.
    #[test]
    fn rbp_is_a_value_only_while_the_frame_pointer_is_omitted() {
        let insts = [lea(Reg::RBP), MachInst::Ret];
        assert_eq!(dead_in(&insts, false), BTreeSet::from([0]));
        assert!(dead_in(&insts, true).is_empty());
    }

    /// RSP is never a value this may drop, frame pointer or not.
    #[test]
    fn rsp_is_never_a_value() {
        let insts = [lea(Reg::RSP), MachInst::Ret];
        assert!(dead_in(&insts, false).is_empty());
        assert!(dead_in(&insts, true).is_empty());
    }

    /// Removing one write can make the write that fed it dead, which is the
    /// common case: a `lea` into a `mov` into nothing.
    #[test]
    fn a_chain_dies_to_a_fixpoint() {
        let insts = [
            lea(Reg::R15),
            MachInst::MovRR {
                size: OpSize::S64,
                dst: Operand::Reg(Reg::R14),
                src: Operand::Reg(Reg::R15),
            },
            MachInst::Ret,
        ];
        assert_eq!(dead_in(&insts, false), BTreeSet::from([0, 1]));
    }
}
