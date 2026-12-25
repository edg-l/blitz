//! Instructions in the final stream that a better choice earlier would have left
//! out: what `BLITZ_DEBUG=waste` names one by one and `BLITZ_DEBUG=stats` counts.
//!
//! Nothing here changes code. Each kind is the visible end of a decision made
//! somewhere else, and the fix belongs there: a copy the scheduler's order forced,
//! an address extraction priced as free. `tests/run_codesize.sh` holds the count to
//! a baseline, which is what notices one coming back.
//!
//! A finding is a claim about the instructions around it and not a proof that
//! removing it is possible under every constraint of the allocator. The number is
//! for comparing two compilers on one program.

use std::collections::{BTreeMap, BTreeSet};

use crate::emit::dead_inst::{Exit, extensions_of_clear_bits, live_out_sets};
use crate::x86::addr::Addr;
use crate::x86::inst::{LabelId, MachInst, Operand};
use crate::x86::reg::{Reg, RegSet};

/// Why an instruction is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Waste {
    /// `mov d, s` where `s` was computed in this block and dies here, and could
    /// have been computed into `d`.
    Copy,
    /// The same, where something in between still reads the old `d`, and computing
    /// `s` after that reader would free the register.
    EarlyDef,
    /// A `cmp` or `test` of operands unchanged since the same one ran.
    Compare,
    /// A `lea` whose only input beside a constant is another `lea`, where one
    /// address holds both.
    Lea,
    /// A zero extension, into another register, of a value that is already
    /// zero-extended and dies here.
    Extension,
    /// A loop closed by an unconditional jump.
    LoopJmp,
}

impl Waste {
    pub fn name(self) -> &'static str {
        match self {
            Waste::Copy => "copy",
            Waste::EarlyDef => "early-def",
            Waste::Compare => "compare",
            Waste::Lea => "lea",
            Waste::Extension => "extension",
            Waste::LoopJmp => "loop-jmp",
        }
    }
}

/// One finding: the instruction at `at`, and the earlier one it repeats or could
/// have been part of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Finding {
    pub at: usize,
    pub because_of: Option<usize>,
    pub kind: Waste,
}

/// Every finding in `insts`, in order, at most one per instruction.
pub fn find_waste(
    insts: &[MachInst],
    labels: &BTreeMap<LabelId, usize>,
    exit: Exit,
) -> Vec<Finding> {
    let leaders = crate::verify::block_leaders(insts, labels);
    let (blocks, succs) = crate::verify::build_cfg(insts, labels, &leaders);
    let live_out = live_out_sets(insts, &blocks, &succs, &BTreeSet::new(), exit);
    let mut clear: BTreeSet<usize> = extensions_of_clear_bits(insts, labels);

    let mut found = Vec::new();
    for (b, (block, live_out)) in blocks.iter().cloned().zip(live_out).enumerate() {
        // `dies[k]`: the registers live after the block's `k`th instruction.
        let mut live = live_out;
        let mut live_after = vec![RegSet::default(); block.len()];
        for i in block.clone().rev() {
            live_after[i - block.start] = live;
            for r in insts[i].defs() {
                live.remove(r);
            }
            live.extend(insts[i].uses());
        }
        for i in block.clone() {
            let dead_after = |r: Reg| !live_after[i - block.start].contains(r);
            let before = block.start..i;
            let closes_a_loop = || {
                matches!(insts[i], MachInst::Jmp { .. })
                    && succs[b].iter().any(|&t| t <= b && reaches(&succs, t, b))
            };
            let finding = closes_a_loop()
                .then_some((None, Waste::LoopJmp))
                .or_else(|| repeated_compare(insts, before.clone(), i))
                .or_else(|| split_address(insts, before.clone(), i, &dead_after))
                .or_else(|| avoidable_copy(insts, before, i, &dead_after))
                .or_else(|| {
                    let src = extension_source(&insts[i])?;
                    (clear.remove(&i) && dead_after(src)).then_some((None, Waste::Extension))
                });
            if let Some((because_of, kind)) = finding {
                found.push(Finding {
                    at: i,
                    because_of,
                    kind,
                });
            }
        }
    }
    found
}

type Found = Option<(Option<usize>, Waste)>;

/// Whether block `to` can be reached from `from` through blocks between the two in
/// layout. The way round an enclosing loop leaves that range, so a stub laid out
/// after a loop that jumps back into the enclosing one does not count.
fn reaches(succs: &[Vec<usize>], from: usize, to: usize) -> bool {
    let mut seen = BTreeSet::from([from]);
    let mut work = vec![from];
    while let Some(block) = work.pop() {
        if block == to {
            return true;
        }
        let next = succs[block].iter().filter(|s| (from..=to).contains(*s));
        work.extend(next.filter(|&&s| seen.insert(s)));
    }
    false
}

fn repeated_compare(insts: &[MachInst], before: std::ops::Range<usize>, i: usize) -> Found {
    if !matches!(
        insts[i],
        MachInst::CmpRR { .. }
            | MachInst::CmpRI { .. }
            | MachInst::TestRR { .. }
            | MachInst::TestRI { .. }
            | MachInst::UcomisdRR { .. }
            | MachInst::UcomissRR { .. }
    ) {
        return None;
    }
    let read = insts[i].uses();
    for j in before.rev() {
        if insts[j] == insts[i] {
            return Some((Some(j), Waste::Compare));
        }
        if insts[j].defs().iter().any(|r| read.contains(r)) {
            return None;
        }
    }
    None
}

/// The last instruction in `before` that writes `reg`.
fn last_def(insts: &[MachInst], before: std::ops::Range<usize>, reg: Reg) -> Option<usize> {
    before.rev().find(|&j| insts[j].defs().contains(&reg))
}

fn split_address(
    insts: &[MachInst],
    before: std::ops::Range<usize>,
    i: usize,
    dead_after: &dyn Fn(Reg) -> bool,
) -> Found {
    let MachInst::Lea {
        size,
        dst: Operand::Reg(dst),
        addr: outer,
    } = &insts[i]
    else {
        return None;
    };
    for inner_reg in [outer.base, outer.index].into_iter().flatten() {
        let Some(j) = last_def(insts, before.clone(), inner_reg) else {
            continue;
        };
        let MachInst::Lea {
            size: inner_size,
            addr: inner,
            ..
        } = &insts[j]
        else {
            continue;
        };
        let inputs: Vec<Reg> = [inner.base, inner.index].into_iter().flatten().collect();
        let unchanged = !insts[j..i]
            .iter()
            .any(|inst| inst.defs().iter().any(|r| inputs.contains(r)));
        if inner_size == size
            && (dead_after(inner_reg) || *dst == inner_reg)
            && unchanged
            && fits_one_address(outer, inner, inner_reg)
        {
            return Some((Some(j), Waste::Lea));
        }
    }
    None
}

/// Whether `outer`, with `inner` in place of `reg`, is still one x86 address.
fn fits_one_address(outer: &Addr, inner: &Addr, reg: Reg) -> bool {
    if outer.base == outer.index {
        return false;
    }
    let disp = i64::from(outer.disp);
    let inner_disp = i64::from(inner.disp);
    if outer.base == Some(reg) {
        // One index between them.
        return (outer.index.is_none() || inner.index.is_none())
            && inner.base.is_some()
            && i32::try_from(disp + inner_disp).is_ok();
    }
    inner.index.is_none()
        && inner.base.is_some()
        && i32::try_from(disp + inner_disp * i64::from(outer.scale)).is_ok()
}

/// The register a zero extension reads.
fn extension_source(inst: &MachInst) -> Option<Reg> {
    match inst {
        MachInst::MovzxBR {
            src: Operand::Reg(r),
            ..
        }
        | MachInst::MovzxWR {
            src: Operand::Reg(r),
            ..
        } => Some(*r),
        _ => None,
    }
}

fn avoidable_copy(
    insts: &[MachInst],
    before: std::ops::Range<usize>,
    i: usize,
    dead_after: &dyn Fn(Reg) -> bool,
) -> Found {
    let (MachInst::MovRR {
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
        ..
    }
    | MachInst::MovapsRR {
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
    }
    | MachInst::MovsdRR {
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
    }
    | MachInst::MovssRR {
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
    }) = &insts[i]
    else {
        return None;
    };
    if dst == src || !dead_after(*src) {
        return None;
    }
    let last = last_def(insts, before.clone(), *src)?;
    // Back over the instructions that update `src` in place, to the one that
    // starts its value.
    let mut first = last;
    while insts[first].uses().contains(src) {
        first = last_def(insts, before.start..first, *src)?;
    }
    // A value an instruction leaves in a register of its own choosing, and one an
    // instruction in between needs in that register, cannot be computed elsewhere.
    if insts[first..i].iter().any(|inst| fixes(inst, *src)) {
        return None;
    }
    let between = &insts[first + 1..i];
    let touches = |inst: &MachInst, r: Reg| inst.uses().contains(&r) || inst.defs().contains(&r);
    if !between.iter().any(|inst| touches(inst, *dst)) {
        return Some((Some(first), Waste::Copy));
    }
    // Computed later instead: nothing in between may read `src`, write `dst`, or
    // change what the computation reads. An instruction that also reads memory or
    // writes flags is left where it is.
    let inputs = insts[first].uses();
    let movable = matches!(
        insts[first],
        MachInst::Lea { .. } | MachInst::MovRR { .. } | MachInst::MovRI { .. }
    );
    let clear = between.iter().all(|inst| {
        !touches(inst, *src)
            && !inst.defs().contains(dst)
            && !inst.defs().iter().any(|r| inputs.contains(r))
    });
    (movable && clear).then_some((Some(first), Waste::EarlyDef))
}

/// Whether `inst` reads or writes `reg` because the encoding names it.
fn fixes(inst: &MachInst, reg: Reg) -> bool {
    match inst {
        MachInst::ShlRCL { .. }
        | MachInst::ShrRCL { .. }
        | MachInst::SarRCL { .. }
        | MachInst::RolRCL { .. } => reg == Reg::RCX,
        MachInst::Idiv { .. }
        | MachInst::Div { .. }
        | MachInst::MulWide { .. }
        | MachInst::Cdq
        | MachInst::Cqo
        | MachInst::Cwd => matches!(reg, Reg::RAX | Reg::RDX),
        MachInst::CallDirect { .. } | MachInst::CallIndirect { .. } | MachInst::Asm(_) => {
            inst.uses().contains(&reg) || inst.defs().contains(&reg)
        }
        MachInst::Pop { .. } => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::condcode::CondCode;
    use crate::x86::inst::OpSize;

    const S64: OpSize = OpSize::S64;

    fn reg(r: Reg) -> Operand {
        Operand::Reg(r)
    }

    fn lea(dst: Reg, base: Reg, index: Option<Reg>, scale: u8, disp: i32) -> MachInst {
        MachInst::Lea {
            size: S64,
            dst: reg(dst),
            addr: Addr::new(Some(base), index, scale, disp),
        }
    }

    fn load(dst: Reg, base: Reg) -> MachInst {
        MachInst::MovRM {
            size: S64,
            dst: reg(dst),
            addr: Addr::new(Some(base), None, 1, 0),
        }
    }

    fn mov(dst: Reg, src: Reg) -> MachInst {
        MachInst::MovRR {
            size: S64,
            dst: reg(dst),
            src: reg(src),
        }
    }

    fn add(dst: Reg, src: Reg) -> MachInst {
        MachInst::AddRR {
            size: S64,
            dst: reg(dst),
            src: reg(src),
        }
    }

    fn cmp(a: Reg, b: Reg) -> MachInst {
        MachInst::CmpRR {
            size: S64,
            dst: reg(a),
            src: reg(b),
        }
    }

    /// The kinds found in `insts` followed by a `ret`, with label 1 on the first.
    fn kinds(insts: &[MachInst]) -> Vec<(usize, Waste)> {
        let mut insts = insts.to_vec();
        insts.push(MachInst::Ret);
        find_waste(&insts, &BTreeMap::from([(1, 0)]), Exit::returning(Reg::RAX))
            .into_iter()
            .map(|f| (f.at, f.kind))
            .collect()
    }

    use Reg::{RAX, RCX, RDI, RDX, RSI};

    #[test]
    fn two_leas_that_fit_one_address() {
        let inner = lea(RCX, RDI, Some(RSI), 8, 0);
        assert_eq!(
            kinds(&[inner.clone(), lea(RAX, RCX, None, 1, 16)]),
            [(1, Waste::Lea)]
        );
        // Two indexes do not fit, and neither does an address read again.
        assert_eq!(kinds(&[inner.clone(), lea(RAX, RCX, Some(RDX), 1, 16)]), []);
        assert_eq!(
            kinds(&[inner, lea(RAX, RCX, None, 1, 16), add(RAX, RCX)]),
            []
        );
    }

    #[test]
    fn a_copy_of_a_value_that_could_have_been_computed_in_place() {
        assert_eq!(
            kinds(&[lea(RCX, RDI, None, 1, 8), add(RCX, RSI), mov(RAX, RCX)]),
            [(2, Waste::Copy)]
        );
        // The source is read again, and the source came in from outside.
        assert_eq!(
            kinds(&[lea(RCX, RDI, None, 1, 8), mov(RAX, RCX), add(RAX, RCX)]),
            []
        );
        assert_eq!(kinds(&[mov(RAX, RDI)]), []);
        // A shift needs its count in RCX.
        let shift = MachInst::ShlRCL {
            size: S64,
            dst: reg(RDX),
        };
        assert_eq!(
            kinds(&[load(RCX, RDI), shift, mov(RAX, RCX), add(RAX, RDX)]),
            []
        );
    }

    #[test]
    fn a_next_index_computed_before_the_last_read_of_the_old_one() {
        let early = [
            lea(RCX, RDX, None, 1, 4),
            load(RAX, RDX),
            mov(RDX, RCX),
            add(RAX, RDX),
        ];
        assert_eq!(kinds(&early), [(2, Waste::EarlyDef)]);
        // Read in between, so it has to be there.
        let needed = [
            lea(RCX, RDX, None, 1, 4),
            load(RAX, RDX),
            add(RAX, RCX),
            mov(RDX, RCX),
            add(RAX, RDX),
        ];
        assert_eq!(kinds(&needed), []);
    }

    #[test]
    fn a_compare_of_operands_nothing_changed() {
        let jcc = MachInst::Jcc {
            cc: CondCode::Slt,
            target: 1,
        };
        assert_eq!(
            kinds(&[cmp(RDI, RSI), add(RAX, RDX), cmp(RDI, RSI), jcc.clone()]),
            [(2, Waste::Compare)]
        );
        assert_eq!(
            kinds(&[cmp(RDI, RSI), add(RDI, RDX), cmp(RDI, RSI), jcc]),
            []
        );
    }

    #[test]
    fn an_extension_of_a_byte_load_and_a_loop_closed_by_a_jmp() {
        let byte = MachInst::MovzxBRM {
            dst: reg(RCX),
            addr: Addr::new(Some(RDI), None, 1, 0),
        };
        let extend = MachInst::MovzxBR {
            dst: reg(RAX),
            src: reg(RCX),
        };
        assert_eq!(
            kinds(&[byte, extend, MachInst::Jmp { target: 1 }]),
            [(1, Waste::Extension), (2, Waste::LoopJmp)]
        );
    }
}
