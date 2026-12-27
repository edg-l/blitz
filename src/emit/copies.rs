//! A copy is not made where all that reads it can read the register it copies.
//!
//! `mov ecx, edx; mov eax, [rsp + rcx*4]` is `mov eax, [rsp + rdx*4]` where the upper half of
//! `rdx` is clear. An index is widened to 64 bits before it is scaled, and which registers hold
//! a 32-bit value with nothing above it is known only once every instruction is chosen, so the
//! allocator sees a new value there and not a copy.
//!
//! The same goes for a byte extended again after a `movzx` loaded it. That one costs an
//! arithmetic operation, where a processor removes a plain copy as it renames registers. One that
//! has to stay is made a plain copy.
//!
//! **What must hold**, all within the block: no reader writes the copy or needs it in that
//! very register, and the register copied is not written while the copy is still read.

use std::collections::{BTreeMap, BTreeSet};

use crate::emit::dead_inst::{Exit, live_out_sets};
use crate::x86::inst::{LabelId, MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

/// Points instructions past the copies they read and adds those copies to `removed`. Indices
/// already in `removed` are treated as absent.
///
/// `extensions` are the zero extensions that clear only bits already clear, which are copies.
pub fn forward_copies(
    insts: &mut [MachInst],
    labels: &BTreeMap<LabelId, usize>,
    exit: Exit,
    extensions: &BTreeSet<usize>,
    removed: &mut BTreeSet<usize>,
) {
    let leaders = crate::verify::block_leaders(insts, labels);
    let (blocks, succs) = crate::verify::build_cfg(insts, labels, &leaders);
    let live_out = live_out_sets(insts, &blocks, &succs, removed, exit);
    for (block, live_out) in blocks.into_iter().zip(live_out) {
        for at in block.clone() {
            if removed.contains(&at) {
                continue;
            }
            let Some((copy, source)) = copied(&insts[at], extensions.contains(&at)) else {
                continue;
            };
            let reach = match insts[at] {
                MachInst::MovRR { .. } => Reach::Addresses,
                _ => Reach::Everywhere,
            };
            let rest = (at + 1..block.end).filter(|i| !removed.contains(i));
            let renaming = Renaming {
                copy,
                source,
                reach,
            };
            if let Some(readers) = readers(insts, rest, renaming, live_out.contains(copy)) {
                for i in readers {
                    renaming.apply(&mut insts[i]);
                }
                removed.insert(at);
            } else if let MachInst::MovzxBR { dst, src } | MachInst::MovzxWR { dst, src } =
                insts[at].clone()
            {
                let size = OpSize::S32;
                insts[at] = MachInst::MovRR { size, dst, src };
            }
        }
    }
}

/// Where a reader of a copy may be pointed past it.
#[derive(Clone, Copy, PartialEq)]
enum Reach {
    /// For a plain copy, which costs nothing where it is: over the kernels, taking more of
    /// them out only moved what is behind them, for a loss as often as a gain.
    Addresses,
    Everywhere,
}

/// Reading `source` in place of `copy`.
#[derive(Clone, Copy)]
struct Renaming {
    copy: Reg,
    source: Reg,
    reach: Reach,
}

impl Renaming {
    /// Has `inst` read the source wherever it can.
    fn apply(self, inst: &mut MachInst) {
        if let Some(addr) = inst.addr_mut() {
            for reg in [&mut addr.base, &mut addr.index] {
                if *reg == Some(self.copy) {
                    *reg = Some(self.source);
                }
            }
        }
        if self.reach == Reach::Addresses {
            return;
        }
        for operand in inst.sources_mut() {
            if *operand == Operand::Reg(self.copy) {
                *operand = Operand::Reg(self.source);
            }
        }
    }
}

/// The register `inst` writes and the one it copies whole.
fn copied(inst: &MachInst, extends_clear: bool) -> Option<(Reg, Reg)> {
    let (dst, src) = match inst {
        MachInst::MovRR { size, dst, src } if *size == OpSize::S64 || extends_clear => (dst, src),
        MachInst::MovzxBR { dst, src } | MachInst::MovzxWR { dst, src } if extends_clear => {
            (dst, src)
        }
        _ => return None,
    };
    match (dst, src) {
        // No address has RSP for its index.
        (Operand::Reg(dst), Operand::Reg(src)) if dst != src && *src != Reg::RSP => {
            Some((*dst, *src))
        }
        _ => None,
    }
}

/// The instructions among `rest` that read the copy, if each could read the source in its place.
fn readers(
    insts: &[MachInst],
    rest: impl Iterator<Item = usize>,
    renaming: Renaming,
    live_out: bool,
) -> Option<Vec<usize>> {
    let Renaming { copy, source, .. } = renaming;
    let mut found = Vec::new();
    let mut source_written = false;
    for i in rest {
        if insts[i].uses().contains(&copy) {
            let mut renamed = insts[i].clone();
            renaming.apply(&mut renamed);
            if source_written || renamed.uses().contains(&copy) {
                return None;
            }
            found.push(i);
        }
        let defs = insts[i].defs();
        if defs.contains(&copy) {
            return Some(found);
        }
        source_written |= defs.contains(&source);
    }
    (!live_out).then_some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::addr::Addr;
    use Reg::{RAX, RCX, RDI, RDX};

    fn copy() -> MachInst {
        MachInst::MovRR {
            size: OpSize::S32,
            dst: Operand::Reg(RCX),
            src: Operand::Reg(RDX),
        }
    }

    fn load(dst: Reg, index: Reg) -> MachInst {
        MachInst::MovRM {
            size: OpSize::S32,
            dst: Operand::Reg(dst),
            addr: Addr::new(Some(RDI), Some(index), 4, 0),
        }
    }

    fn step(reg: Reg) -> MachInst {
        MachInst::Inc {
            size: OpSize::S32,
            dst: Operand::Reg(reg),
        }
    }

    /// What is left of `insts` and a `ret`, with instruction 0 a copy if `extends_clear`.
    fn forward(insts: &[MachInst], extends_clear: bool) -> Vec<MachInst> {
        let mut insts = insts.to_vec();
        insts.push(MachInst::Ret);
        let extensions = extends_clear.then_some(0).into_iter().collect();
        let mut removed = BTreeSet::new();
        forward_copies(
            &mut insts,
            &BTreeMap::new(),
            Exit::returning(Reg::RAX),
            &extensions,
            &mut removed,
        );
        let left = insts.into_iter().enumerate();
        left.filter(|(i, inst)| !removed.contains(i) && *inst != MachInst::Ret)
            .map(|(_, inst)| inst)
            .collect()
    }

    #[test]
    fn an_index_reads_the_register_it_was_copied_from() {
        let insts = [copy(), load(RAX, RCX), step(RDX)];
        assert_eq!(forward(&insts, true), [load(RAX, RDX), step(RDX)]);
        assert_eq!(forward(&insts, false), insts);
    }

    #[test]
    fn the_copy_stays_where_its_source_changes_first() {
        let insts = [copy(), step(RDX), load(RAX, RCX)];
        assert_eq!(forward(&insts, true), insts);
    }

    #[test]
    fn the_copy_stays_where_a_reader_writes_it() {
        let insts = [copy(), load(RAX, RCX), step(RCX)];
        assert_eq!(forward(&insts, true), insts);
    }

    #[test]
    fn a_byte_extended_twice_is_compared_where_it_was_loaded() {
        let extend = MachInst::MovzxBR {
            dst: Operand::Reg(RCX),
            src: Operand::Reg(RDX),
        };
        let compare = |with| MachInst::CmpRR {
            size: OpSize::S32,
            dst: Operand::Reg(with),
            src: Operand::Reg(RAX),
        };
        let insts = [extend, compare(RCX)];
        assert_eq!(forward(&insts, true), [compare(RDX)]);
        assert_eq!(forward(&insts, false), insts);
    }

    #[test]
    fn a_word_extended_twice_that_is_written_is_a_plain_copy() {
        let extend = MachInst::MovzxWR {
            dst: Operand::Reg(RCX),
            src: Operand::Reg(RDX),
        };
        let insts = [extend, step(RCX)];
        assert_eq!(forward(&insts, true), [copy(), step(RCX)]);
        assert_eq!(forward(&insts, false), insts);
    }

    #[test]
    fn a_shift_count_stays_in_its_register() {
        let shift = MachInst::ShlRCL {
            size: OpSize::S32,
            dst: Operand::Reg(RAX),
        };
        let insts = [copy(), shift];
        assert_eq!(forward(&insts, true), insts);
    }

    #[test]
    fn a_load_over_its_own_index_ends_the_copy() {
        let insts = [copy(), load(RCX, RCX), step(RCX)];
        assert_eq!(forward(&insts, true), [load(RCX, RDX), step(RCX)]);
    }
}
