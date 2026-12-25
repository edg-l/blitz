//! Re-emit a comparison wherever its flags would otherwise be read after
//! something wrote EFLAGS.
//!
//! Every `Icmp` over one pair of operands is merged onto a single shared
//! compare by `egraph::isel::apply_icmp_isel`, which is sound as an equality --
//! `a == b` and `a != b` set identical flags. What it also does is make one
//! Flags value live across everything between its consumers, and the scheduler
//! sinks each consumer to its own use, so a `call` lands in between:
//!
//! ```text
//!    cmp    eax,0x1
//!    cmove  edx,eax      <- reads the compare
//!    call   printf
//!    cmovne edx,eax      <- reads printf's flags
//! ```
//!
//! EFLAGS is in no register file and no store reaches it, so the spiller cannot
//! rescue this the way it rescues an ordinary value. The answer is the one used
//! for a constant, which is cheap enough to recompute rather than keep: emit
//! the comparison again where it is needed.
//!
//! This runs on the schedules *before* register allocation, so the operands the
//! re-emitted compare reads have their live ranges extended by it and the
//! allocator sees the graph it is going to colour.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::effectful::SyncOp;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::regalloc::carry_vreg_type;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::reg::RegClass;

/// Whether executing this op can leave EFLAGS holding something else.
///
/// Stated as an allowlist of ops that certainly do not write flags, so an op
/// added later is treated as clobbering until someone says otherwise. The cost
/// of being wrong in that direction is one redundant compare; the cost of being
/// wrong in the other is a `cmov` reading a stranger's flags.
pub(crate) fn writes_flags(op: &Op) -> bool {
    !matches!(
        op,
        // No code, or code that only moves bits.
        Op::Pure(
            PureOp::Iconst(..)
                | PureOp::Fconst(..)
                | PureOp::Param(..)
                | PureOp::BlockParam(..)
                | PureOp::Proj0
                | PureOp::Proj1
                | PureOp::Addr { .. }
        ) | Op::Pseudo(
            PseudoOp::StackAddr(..)
                | PseudoOp::GlobalAddr(..)
                | PseudoOp::ThreadLocalAddr(..)
                | PseudoOp::SpillStore(..)
                | PseudoOp::SpillLoad(..)
                | PseudoOp::XmmSpillStore(..)
                | PseudoOp::XmmSpillLoad(..)
                | PseudoOp::LoadResult(..)
                | PseudoOp::StoreBarrier
                // `xchg` and `mfence` leave the flags alone; `lock xadd` and
                // `lock cmpxchg` do not, and machine code may not.
                | PseudoOp::SyncBarrier(
                    SyncOp::Store
                        | SyncOp::AtomicStore
                        | SyncOp::Fence
                        | SyncOp::CompilerFence
                )
                | PseudoOp::SyncResult(_, SyncOp::Load | SyncOp::Exchange, _)
                | PseudoOp::TerminatorArgs(..)
                | PseudoOp::BranchCond
        )
        // `lea` computes an address without touching flags, which is most of
        // why it is worth selecting; a standalone `Addr` is one too. `cmov` and `setcc` read them and write
        // none. The SSE arithmetic and conversions leave EFLAGS alone --
        // `ucomis[ds]` is the exception and is absent here on purpose. No SSE2
    // integer instruction writes them either.
        | Op::Mach(
            MachOp::X86Lea2
                | MachOp::X86Lea3 { .. }
                | MachOp::X86Lea4 { .. }
                | MachOp::X86Cmov(..)
                | MachOp::X86Setcc(..)
                | MachOp::X86Bswap
                | MachOp::X86Movsx { .. }
                | MachOp::X86Movzx { .. }
                | MachOp::X86Addsd
                | MachOp::X86Subsd
                | MachOp::X86Mulsd
                | MachOp::X86Divsd
                | MachOp::X86Sqrtsd
                | MachOp::X86Addss
                | MachOp::X86Subss
                | MachOp::X86Mulss
                | MachOp::X86Divss
                | MachOp::X86Sqrtss
                | MachOp::X86Cvtsi2sd(..)
                | MachOp::X86Cvtsi2ss(..)
                | MachOp::X86Cvttsd2si(..)
                | MachOp::X86Cvttss2si(..)
                | MachOp::X86Cvtsd2ss
                | MachOp::X86Cvtss2sd
                | MachOp::X86Sse(_)
        )
    ) && !matches!(op, Op::Mach(MachOp::X86Bits(op)) if !op.writes_flags())
}

/// Where the flags `flags` hold were written: the index in `sched` of the
/// instruction that set EFLAGS, and of the `Proj1` that names them when they
/// are one half of an ALU pair.
///
/// The `Proj1` emits no code. It is a name for the pair's flags half, and the
/// scheduler places it wherever the dependence order allows -- after an
/// instruction that has since overwritten EFLAGS, if that is where it lands. So
/// the write is the pair's producer, never the projection, and both this pass
/// and `verify::verify_flags_liveness` ask here rather than reading the
/// position of whatever defines the VReg.
pub(crate) fn flags_origin(
    sched: &[ScheduledInst],
    defs: &BTreeMap<VReg, usize>,
    flags: VReg,
) -> Option<(usize, Option<usize>)> {
    let at = *defs.get(&flags)?;
    if sched[at].op == Op::Pure(PureOp::Proj1) {
        let pair = *sched[at].operands.first()?;
        return Some((*defs.get(&pair)?, Some(at)));
    }
    Some((at, None))
}

/// Re-emit the instruction that set each Flags operand's EFLAGS wherever
/// something else has written EFLAGS since. Returns how many were re-emitted.
pub(super) fn remat_flags(
    block_schedules: &mut [Vec<ScheduledInst>],
    classes: &BTreeMap<VReg, RegClass>,
    vreg_types: &mut BTreeMap<VReg, Type>,
    next_vreg: &mut u32,
) -> usize {
    let mut inserted = 0;
    let mut fresh = || {
        let v = VReg(*next_vreg);
        *next_vreg += 1;
        v
    };

    for sched in block_schedules.iter_mut() {
        let mut out: Vec<ScheduledInst> = Vec::with_capacity(sched.len());
        // Where each VReg was defined in `out`, and where EFLAGS was last
        // written.
        let mut defs: BTreeMap<VReg, usize> = BTreeMap::new();
        let mut last_write: Option<usize> = None;

        for inst in sched.iter() {
            let mut inst = inst.clone();

            for operand in inst.operands.iter_mut() {
                if classes.get(operand) != Some(&RegClass::Flags) {
                    continue;
                }
                // Defined in another block: flags are never a block parameter,
                // so there is nothing to re-emit from here.
                let Some((writer, proj)) = flags_origin(&out, &defs, *operand) else {
                    continue;
                };
                if last_write.is_none_or(|w| w <= writer) {
                    continue;
                }
                // The writer again, then its projection when the flags are a
                // pair's half. A writer whose value nothing reads is lowered as
                // the flags-only form (`cmp` for a dead `sub`).
                let mut again = out[writer].clone();
                // Lowering takes the comparison's width from this type.
                again.dst = fresh();
                carry_vreg_type(vreg_types, out[writer].dst, again.dst);
                defs.insert(again.dst, out.len());
                last_write = Some(out.len());
                let mut flags = again.dst;
                out.push(again);
                if let Some(p) = proj {
                    let mut name = out[p].clone();
                    name.operands = vec![flags];
                    name.dst = fresh();
                    carry_vreg_type(vreg_types, out[p].dst, name.dst);
                    flags = name.dst;
                    defs.insert(flags, out.len());
                    out.push(name);
                }
                *operand = flags;
                inserted += 1;
            }

            if writes_flags(&inst.op) {
                last_write = Some(out.len());
            }
            defs.insert(inst.dst, out.len());
            out.push(inst);
        }

        *sched = out;
    }

    // A projection whose every reader moved to a re-emitted one names flags
    // nothing reads, and its operand would keep the pair's register taken from
    // the producer down to here.
    if inserted > 0 {
        let read: BTreeSet<VReg> = block_schedules
            .iter()
            .flatten()
            .flat_map(|inst| inst.operands.iter().copied())
            .collect();
        for sched in block_schedules.iter_mut() {
            sched.retain(|inst| {
                inst.op != Op::Pure(PureOp::Proj1)
                    || classes.get(&inst.dst) != Some(&RegClass::Flags)
                    || read.contains(&inst.dst)
            });
        }
    }

    inserted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::inst;

    /// The scheduler may place the `Proj1` naming a pair's flags after an
    /// instruction that has since written EFLAGS. The flags were written where
    /// the pair's producer ran, so the read is stale, and what gets re-emitted
    /// is the producer -- a bare `Proj1` would compute nothing.
    #[test]
    fn flags_named_by_a_late_projection_are_written_by_the_pair() {
        let mut sched = vec![vec![
            inst(Op::Pure(PureOp::Param(0, Type::I32)), 0, &[]),
            inst(Op::Pure(PureOp::Param(1, Type::I32)), 1, &[]),
            inst(Op::Mach(MachOp::X86Sub), 2, &[0, 1]),
            inst(Op::Mach(MachOp::X86AddI(1)), 3, &[0]),
            inst(Op::Pure(PureOp::Proj1), 4, &[2]),
            inst(
                Op::Mach(MachOp::X86Cmov(crate::ir::condcode::CondCode::Ne)),
                5,
                &[4, 0, 1],
            ),
        ]];
        let classes: BTreeMap<VReg, RegClass> = (0..6)
            .map(|v| {
                (
                    VReg(v),
                    if v == 4 {
                        RegClass::Flags
                    } else {
                        RegClass::GPR
                    },
                )
            })
            .collect();
        let pair = Type::Pair(Box::new(Type::I32), Box::new(Type::Flags));
        let mut types = BTreeMap::from([(VReg(2), pair.clone()), (VReg(4), Type::Flags)]);
        let mut next = 6;
        assert_eq!(remat_flags(&mut sched, &classes, &mut types, &mut next), 1);

        let out = &sched[0];
        let cmov = out.last().expect("the cmov");
        let read = cmov.operands[0];
        let name = out
            .iter()
            .find(|i| i.dst == read)
            .expect("the flags it reads");
        assert_eq!(name.op, Op::Pure(PureOp::Proj1));
        let writer = out
            .iter()
            .position(|i| i.dst == name.operands[0])
            .expect("their writer");
        assert_eq!(out[writer].op, Op::Mach(MachOp::X86Sub));
        assert_eq!(types.get(&out[writer].dst), Some(&pair));
        assert!(
            out.iter().all(|i| i.dst != VReg(4)),
            "the projection nothing reads any more must go"
        );
        let add = out.iter().position(|i| i.dst == VReg(3)).expect("the add");
        assert!(
            writer > add,
            "the re-emitted sub must follow the add that clobbered EFLAGS"
        );
    }
    /// A standalone address is a `lea`, which leaves EFLAGS alone, so a compare
    /// read across one needs no second copy.
    #[test]
    fn an_address_between_a_compare_and_its_reader_is_not_a_clobber() {
        let mut sched = vec![vec![
            inst(Op::Pure(PureOp::Param(0, Type::I64)), 0, &[]),
            inst(Op::Pure(PureOp::Param(1, Type::I64)), 1, &[]),
            inst(Op::Mach(MachOp::X86Sub), 2, &[0, 1]),
            inst(Op::Pure(PureOp::Proj1), 3, &[2]),
            inst(Op::Pure(PureOp::Addr { scale: 1, disp: 1 }), 4, &[0]),
            inst(
                Op::Mach(MachOp::X86Cmov(crate::ir::condcode::CondCode::Ne)),
                5,
                &[3, 4, 1],
            ),
        ]];
        let classes = BTreeMap::from([(VReg(3), RegClass::Flags)]);
        assert_eq!(
            remat_flags(&mut sched, &classes, &mut BTreeMap::new(), &mut 6),
            0
        );
    }
}
