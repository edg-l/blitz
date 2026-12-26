//! A load, one operation on it and a store back become one instruction.
//!
//! `mov r, [m]; add r, s; mov [m], r` is `add [m], s`: two instructions fewer in
//! the loops that update an array element in place.
//!
//! **Why at machine level.** Loads and stores are effects of the CFG, so the
//! e-graph never holds one beside the arithmetic it feeds, and before allocation
//! a value read once in its block may still be read in another. Register liveness
//! answers that here, the same one [`crate::emit::dead_inst`] uses.
//!
//! **What must hold.** The load and the arithmetic both move down to the store. So
//! between them nothing may write memory or an address register, and the loaded
//! value may have no other reader. The arithmetic's flag write moves too, so only
//! instructions that neither read nor write EFLAGS may lie between it and the
//! store; every reader after the store then sees the same flags. A sum made by `lea` writes none, and
//! becomes an `add` only where none are read behind the store.
//!
//! **A load alone is not folded into the integer operation reading it.** `add d, [m]`
//! saves one instruction and no cycles, and where `m` was just stored to it can
//! double the time: Zen 4 forwards a store to a plain `mov` at almost no cost, and
//! to no other instruction.
//!
//! **A scalar floating-point operation does take its load.** Vector registers have no
//! such shortcut: a chain through memory runs at the same speed either way, and
//! `addsd x, [m]` is one operation less for the front end.
//!
//! **A load into a vector register does fold.** `mov r, [m]; movd x, r` is
//! `movss x, [m]`, which clears the lanes above as `movd` does. It saves the trip
//! through a general register, one per lane where a vector is gathered. The other way
//! round, `movd r, x; mov [m], r` is `movss [m], x`, one per lane where a vector is
//! scattered.
//!
//! **A sign extension takes the byte or word it extends.** `movzx r, [m]; movsx d, r` is
//! `movsx d, [m]`. A 32-bit load keeps its own `mov`, which is the instruction a store is
//! forwarded to at almost no cost.
//!
//! **A stored constant is the store's immediate.** `mov r, k; mov [m], r` is `mov [m], k`. A
//! loop that stores a constant ends with the register dead only as the whole function shows.
//!
//! Only 32- and 64-bit accesses fold into arithmetic. A narrow one is a widening load, 32-bit
//! arithmetic and a truncating store, whose flags are those of the wide result.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use crate::emit::dead_inst::{Exit, live_out_sets};
use crate::emit::peephole::flags_dead_after;
use crate::ir::vector::FloatOp;
use crate::x86::addr::Addr;
use crate::x86::inst::{AluOp, LabelId, MachInst, OpSize, Operand};
use crate::x86::reg::{Reg, RegSet};

/// Replaces each foldable store in `insts` with the memory form and adds the load
/// and the arithmetic it absorbs to `removed`. Indices already in `removed` are
/// treated as absent.
pub fn fold_memory_updates(
    insts: &mut [MachInst],
    labels: &BTreeMap<LabelId, usize>,
    exit: Exit,
    removed: &mut BTreeSet<usize>,
) {
    let leaders = crate::verify::block_leaders(insts, labels);
    let (blocks, succs) = crate::verify::build_cfg(insts, labels, &leaders);
    let live_out = live_out_sets(insts, &blocks, &succs, removed, exit);
    for (range, live_out) in blocks.into_iter().zip(live_out) {
        let mut block = Block {
            insts,
            range,
            live_out,
            removed,
        };
        for at in block.range.clone() {
            block.fold_into_store(at);
            block.fold_sum_into_store(at);
            block.fold_constant_into_store(at);
            block.fold_into_vector_load(at);
            block.fold_into_vector_store(at);
            block.fold_into_float(at);
            block.fold_into_extension(at);
        }
    }
}

struct Block<'a> {
    insts: &'a mut [MachInst],
    range: Range<usize>,
    live_out: RegSet,
    removed: &'a mut BTreeSet<usize>,
}

/// The second operand of an arithmetic instruction whose first is a register.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    Reg(Reg),
    Imm(i32),
}

impl Block<'_> {
    /// Instructions before `at` in the block, nearest first.
    fn before(&self, at: usize) -> impl Iterator<Item = (usize, &MachInst)> {
        (self.range.start..at)
            .rev()
            .filter(|i| !self.removed.contains(i))
            .map(|i| (i, &self.insts[i]))
    }

    fn dead_after(&self, at: usize, reg: Reg) -> bool {
        for i in at + 1..self.range.end {
            if self.removed.contains(&i) {
                continue;
            }
            if self.insts[i].uses().contains(&reg) {
                return false;
            }
            if self.insts[i].defs().contains(&reg) {
                return true;
            }
        }
        !self.live_out.contains(reg)
    }

    /// The instruction that writes `value` before `at`, and what those between the two write and
    /// read, if they are moves and address computations alone.
    fn made_before(&self, at: usize, value: Reg) -> Option<(usize, Vec<Reg>, Vec<Reg>)> {
        let (mut written, mut read) = (Vec::new(), Vec::new());
        for (i, inst) in self.before(at) {
            if inst.defs().contains(&value) {
                return Some((i, written, read));
            }
            if !leaves_flags(inst) {
                return None;
            }
            written.extend(inst.defs());
            read.extend(inst.uses());
        }
        None
    }

    /// `mov a, [m]; lea r, [a + b]; mov [m], r` becomes `add [m], b`, where no one reads the
    /// flags that the `lea` left alone.
    ///
    /// Only where `m` has an index. On Zen 4 a walk over an array then takes 1.08 cycles for each
    /// element instead of 1.39. At a fixed place both forms take 1.02, and the `add` made
    /// programs that keep a sum in the frame slower.
    fn fold_sum_into_store(&mut self, at: usize) -> Option<()> {
        if self.removed.contains(&at) {
            return None;
        }
        let MachInst::MovMR {
            size,
            addr,
            src: Operand::Reg(value),
        } = self.insts[at].clone()
        else {
            return None;
        };
        if !foldable(size)
            || addr.index.is_none()
            || reads(&addr, value)
            || !self.dead_after(at, value)
        {
            return None;
        }
        let (sum_at, written, read) = self.made_before(at, value)?;
        let (sum_size, a, b) = sum(&self.insts[sum_at])?;
        if sum_size != size
            || a == b
            || read.contains(&value)
            || written.iter().any(|r| reads(&addr, *r))
            || !flags_dead_after(&self.insts[..self.range.end], at)
        {
            return None;
        }
        let (load_at, src) = [(a, b), (b, a)].into_iter().find_map(|(loaded, other)| {
            // Only the sum reads `loaded`, and `other` still is at the store what it was there.
            let gone = |r| written.contains(&r) || self.dead_after(at, r);
            if written.contains(&other)
                || read.contains(&loaded)
                || loaded != value && !gone(loaded)
            {
                return None;
            }
            let (load_at, from) = self.load_reaching(sum_at, loaded, size)?;
            (from == addr).then_some((load_at, other))
        })?;
        self.insts[at] = MachInst::AluMR {
            op: AluOp::Add,
            size,
            addr,
            src: Operand::Reg(src),
        };
        self.removed.extend([load_at, sum_at]);
        Some(())
    }

    /// The load `value = [addr]` of `size`, into a register of either file, that
    /// reaches `at`, if the access can move down to `at` and nothing between reads
    /// `value`.
    fn load_reaching(&self, at: usize, value: Reg, size: OpSize) -> Option<(usize, Addr)> {
        let mut written: Vec<Reg> = Vec::new();
        for (i, inst) in self.before(at) {
            if let Some((d, s, addr)) = plain_load(inst)
                && d == value
            {
                let moves = s == size && !written.iter().any(|r| reads(addr, *r));
                return moves.then(|| (i, addr.clone()));
            }
            let defs = inst.defs();
            if writes_memory(inst) || defs.contains(&value) || inst.uses().contains(&value) {
                return None;
            }
            written.extend(defs);
        }
        None
    }

    /// `mov r, [m]; movd x, r` becomes `movss x, [m]`, and `movq` becomes `movsd`.
    fn fold_into_vector_load(&mut self, at: usize) -> Option<()> {
        if self.removed.contains(&at) {
            return None;
        }
        let (dst, value, size) = match &self.insts[at] {
            MachInst::MovdToXmm {
                dst,
                src: Operand::Reg(value),
            } => (dst.clone(), *value, OpSize::S32),
            MachInst::MovqToXmm {
                dst,
                src: Operand::Reg(value),
            } => (dst.clone(), *value, OpSize::S64),
            _ => return None,
        };
        if !self.dead_after(at, value) {
            return None;
        }
        let (load_at, addr) = self.load_reaching(at, value, size)?;
        self.insts[at] = match size {
            OpSize::S32 => MachInst::MovssRM { dst, addr },
            _ => MachInst::MovsdRM { dst, addr },
        };
        self.removed.insert(load_at);
        Some(())
    }

    /// `movd r, x; mov [m], r` becomes `movss [m], x`, and `movq` becomes `movsd`.
    fn fold_into_vector_store(&mut self, at: usize) -> Option<()> {
        let MachInst::MovMR {
            size,
            addr,
            src: Operand::Reg(value),
        } = self.insts[at].clone()
        else {
            return None;
        };
        if reads(&addr, value) || !self.dead_after(at, value) {
            return None;
        }
        let (take_at, src) = self.lane_reaching(at, value, size)?;
        self.insts[at] = match size {
            OpSize::S32 => MachInst::MovssMR { addr, src },
            _ => MachInst::MovsdMR { addr, src },
        };
        self.removed.insert(take_at);
        Some(())
    }

    /// The `movd value, x` of `size` that reaches `at`, and `x`, if `x` still holds the
    /// lane there and nothing between reads `value`.
    fn lane_reaching(&self, at: usize, value: Reg, size: OpSize) -> Option<(usize, Operand)> {
        let mut written: Vec<Reg> = Vec::new();
        for (i, inst) in self.before(at) {
            let defs = inst.defs();
            if defs.contains(&value) {
                let (src, taken) = match inst {
                    MachInst::MovdFromXmm { src, .. } => (src, OpSize::S32),
                    MachInst::MovqFromXmm { src, .. } => (src, OpSize::S64),
                    _ => return None,
                };
                let moves = taken == size && !inst.uses().iter().any(|x| written.contains(x));
                return moves.then(|| (i, src.clone()));
            }
            if inst.uses().contains(&value) {
                return None;
            }
            written.extend(defs);
        }
        None
    }

    /// `movsd y, [m]; addsd x, y` becomes `addsd x, [m]`.
    fn fold_into_float(&mut self, at: usize) -> Option<()> {
        if self.removed.contains(&at) {
            return None;
        }
        let (op, double, dst, value) = scalar_float(&self.insts[at])?;
        if dst == value || !self.dead_after(at, value) {
            return None;
        }
        let size = if double { OpSize::S64 } else { OpSize::S32 };
        let (load_at, addr) = self.load_reaching(at, value, size)?;
        self.insts[at] = MachInst::FloatRM {
            op,
            double,
            dst: Operand::Reg(dst),
            addr,
        };
        self.removed.insert(load_at);
        Some(())
    }

    /// `mov r, k; mov [m], r` becomes `mov [m], k`.
    ///
    /// The immediate is sign-extended from 32 bits, so a wider constant keeps its register.
    fn fold_constant_into_store(&mut self, at: usize) -> Option<()> {
        if self.removed.contains(&at) {
            return None;
        }
        let MachInst::MovMR {
            size,
            addr,
            src: Operand::Reg(value),
        } = &self.insts[at]
        else {
            return None;
        };
        if reads(addr, *value) || !self.dead_after(at, *value) {
            return None;
        }
        let (set_at, inst) = self
            .before(at)
            .find(|(_, inst)| inst.defs().contains(value) || inst.uses().contains(value))?;
        let (set_size, constant) = constant(inst)?;
        let sets_flags = !leaves_flags(inst);
        if set_size != *size
            || sets_flags && !flags_dead_after(&self.insts[..self.range.end], set_at)
        {
            return None;
        }
        self.insts[at] = MachInst::MovMI {
            size: *size,
            addr: addr.clone(),
            imm: i32::try_from(constant).ok()?,
        };
        self.removed.insert(set_at);
        Some(())
    }

    /// `movzx r, byte [m]; movsx d, r` becomes `movsx d, byte [m]`, and so for a word.
    fn fold_into_extension(&mut self, at: usize) -> Option<()> {
        if self.removed.contains(&at) {
            return None;
        }
        let (dst, value, size) = match &self.insts[at] {
            MachInst::MovsxBR {
                dst,
                src: Operand::Reg(value),
            } => (dst.clone(), *value, OpSize::S8),
            MachInst::MovsxWR {
                dst,
                src: Operand::Reg(value),
            } => (dst.clone(), *value, OpSize::S16),
            _ => return None,
        };
        if dst != Operand::Reg(value) && !self.dead_after(at, value) {
            return None;
        }
        let (load_at, addr) = self.load_reaching(at, value, size)?;
        self.insts[at] = match size {
            OpSize::S8 => MachInst::MovsxBRM { dst, addr },
            _ => MachInst::MovsxWRM { dst, addr },
        };
        self.removed.insert(load_at);
        Some(())
    }

    /// `mov r, [m]; op r, s; mov [m], r` becomes `op [m], s`.
    fn fold_into_store(&mut self, at: usize) -> Option<()> {
        if self.removed.contains(&at) {
            return None;
        }
        let MachInst::MovMR {
            size,
            addr,
            src: Operand::Reg(value),
        } = self.insts[at].clone()
        else {
            return None;
        };
        if !foldable(size) || reads(&addr, value) {
            return None;
        }

        // The arithmetic that computed the stored value, with nothing between it
        // and the store that the flag write moving down would disturb.
        let (op_at, written, read) = self.made_before(at, value)?;
        let (op, op_size, _, source) = arithmetic(&self.insts[op_at])?;
        if op_size != size
            || source == Source::Reg(value)
            || read.contains(&value)
            || written.iter().any(|r| reads(&addr, *r))
            || !self.dead_after(at, value)
        {
            return None;
        }

        let same_cell = |load: &(usize, Addr)| load.1 == addr;
        let (load_at, source) =
            if let Some((i, _)) = self.load_reaching(op_at, value, size).filter(same_cell) {
                if let Source::Reg(s) = source
                    && written.contains(&s)
                {
                    return None;
                }
                (i, source)
            } else if let Source::Reg(s) = source
            && op.is_commutative()
            // The load gave `s` a new value, so the store's address is another one.
            && !reads(&addr, s)
            && !read.contains(&s)
            && (written.contains(&s) || self.dead_after(at, s))
            {
                let (i, _) = self.load_reaching(op_at, s, size).filter(same_cell)?;
                (i, Source::Reg(value))
            } else {
                return None;
            };

        self.insts[at] = match source {
            Source::Reg(s) => MachInst::AluMR {
                op,
                size,
                addr,
                src: Operand::Reg(s),
            },
            Source::Imm(imm) => MachInst::AluMI {
                op,
                size,
                addr,
                imm,
            },
        };
        self.removed.extend([load_at, op_at]);
        Some(())
    }
}

/// The register a load fills, how much it reads and where from.
fn plain_load(inst: &MachInst) -> Option<(Reg, OpSize, &Addr)> {
    let (dst, size, addr) = match inst {
        MachInst::MovRM { size, dst, addr } => (dst, *size, addr),
        MachInst::MovzxBRM { dst, addr } => (dst, OpSize::S8, addr),
        MachInst::MovzxWRM { dst, addr } => (dst, OpSize::S16, addr),
        MachInst::MovssRM { dst, addr } => (dst, OpSize::S32, addr),
        MachInst::MovsdRM { dst, addr } => (dst, OpSize::S64, addr),
        _ => return None,
    };
    match dst {
        Operand::Reg(dst) => Some((*dst, size, addr)),
        Operand::VReg(_) => None,
    }
}

/// The constant `inst` puts in a register, and how much of the register it writes.
fn constant(inst: &MachInst) -> Option<(OpSize, i64)> {
    match inst {
        MachInst::MovRI { size, imm, .. } => Some((*size, *imm)),
        MachInst::XorRR { size, dst, src } if dst == src => Some((*size, 0)),
        _ => None,
    }
}

/// `dst = dst op src` on an `f64`, or on an `f32` when the flag is false.
fn scalar_float(inst: &MachInst) -> Option<(FloatOp, bool, Reg, Reg)> {
    let (op, double, dst, src) = match inst {
        MachInst::AddsdRR { dst, src } => (FloatOp::Add, true, dst, src),
        MachInst::SubsdRR { dst, src } => (FloatOp::Sub, true, dst, src),
        MachInst::MulsdRR { dst, src } => (FloatOp::Mul, true, dst, src),
        MachInst::DivsdRR { dst, src } => (FloatOp::Div, true, dst, src),
        MachInst::AddssRR { dst, src } => (FloatOp::Add, false, dst, src),
        MachInst::SubssRR { dst, src } => (FloatOp::Sub, false, dst, src),
        MachInst::MulssRR { dst, src } => (FloatOp::Mul, false, dst, src),
        MachInst::DivssRR { dst, src } => (FloatOp::Div, false, dst, src),
        _ => return None,
    };
    match (dst, src) {
        (Operand::Reg(dst), Operand::Reg(src)) => Some((op, double, *dst, *src)),
        _ => None,
    }
}

fn foldable(size: OpSize) -> bool {
    matches!(size, OpSize::S32 | OpSize::S64)
}

fn reads(addr: &Addr, reg: Reg) -> bool {
    addr.base == Some(reg) || addr.index == Some(reg)
}

/// Whether a load may not move down past `inst`.
pub(super) fn writes_memory(inst: &MachInst) -> bool {
    inst.mem_store_addr().is_some()
        || matches!(
            inst,
            MachInst::CallDirect { .. }
                | MachInst::CallIndirect { .. }
                | MachInst::Asm(_)
                | MachInst::Push { .. }
                | MachInst::PushM { .. }
                | MachInst::Pop { .. }
        )
}

/// Moves and address computations: neither read nor write EFLAGS or write memory.
fn leaves_flags(inst: &MachInst) -> bool {
    matches!(
        inst,
        MachInst::MovRR { .. }
            | MachInst::MovRI { .. }
            | MachInst::MovRM { .. }
            | MachInst::MovzxBRM { .. }
            | MachInst::MovzxWRM { .. }
            | MachInst::MovsxBRM { .. }
            | MachInst::MovsxWRM { .. }
            | MachInst::MovzxBR { .. }
            | MachInst::MovzxWR { .. }
            | MachInst::MovsxBR { .. }
            | MachInst::MovsxWR { .. }
            | MachInst::MovsxDR { .. }
            | MachInst::Lea { .. }
    )
}

/// The two registers whose sum a `lea` is.
fn sum(inst: &MachInst) -> Option<(OpSize, Reg, Reg)> {
    match inst {
        MachInst::Lea { size, addr, .. } if addr.scale == 1 && addr.disp == 0 => {
            Some((*size, addr.base?, addr.index?))
        }
        _ => None,
    }
}

/// `dst = dst op source`, for the operations with memory forms.
fn arithmetic(inst: &MachInst) -> Option<(AluOp, OpSize, Reg, Source)> {
    let (op, size, dst, source) = match inst {
        MachInst::AddRR { size, dst, src } => (AluOp::Add, size, dst, Ok(src)),
        MachInst::SubRR { size, dst, src } => (AluOp::Sub, size, dst, Ok(src)),
        MachInst::AndRR { size, dst, src } => (AluOp::And, size, dst, Ok(src)),
        MachInst::OrRR { size, dst, src } => (AluOp::Or, size, dst, Ok(src)),
        MachInst::XorRR { size, dst, src } => (AluOp::Xor, size, dst, Ok(src)),
        MachInst::AddRI { size, dst, imm } => (AluOp::Add, size, dst, Err(*imm)),
        MachInst::SubRI { size, dst, imm } => (AluOp::Sub, size, dst, Err(*imm)),
        MachInst::AndRI { size, dst, imm } => (AluOp::And, size, dst, Err(*imm)),
        MachInst::OrRI { size, dst, imm } => (AluOp::Or, size, dst, Err(*imm)),
        MachInst::XorRI { size, dst, imm } => (AluOp::Xor, size, dst, Err(*imm)),
        // `inc` and `dec` leave CF alone and stand only where no flag they
        // write is read, so `add` and `sub` of 1 replace them exactly.
        MachInst::Inc { size, dst } => (AluOp::Add, size, dst, Err(1)),
        MachInst::Dec { size, dst } => (AluOp::Sub, size, dst, Err(1)),
        _ => return None,
    };
    let Operand::Reg(dst) = dst else { return None };
    let source = match source {
        Ok(Operand::Reg(s)) => Source::Reg(*s),
        Ok(Operand::VReg(_)) => return None,
        Err(imm) => Source::Imm(imm),
    };
    Some((op, *size, *dst, source))
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: OpSize = OpSize::S32;

    fn at(base: Reg) -> Addr {
        Addr::new(Some(base), None, 1, 0)
    }
    fn load(dst: Reg, base: Reg) -> MachInst {
        MachInst::MovRM {
            size: S,
            dst: Operand::Reg(dst),
            addr: at(base),
        }
    }
    fn store(base: Reg, src: Reg) -> MachInst {
        MachInst::MovMR {
            size: S,
            addr: at(base),
            src: Operand::Reg(src),
        }
    }
    fn add(dst: Reg, src: Reg) -> MachInst {
        MachInst::AddRR {
            size: S,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        }
    }
    fn sub(dst: Reg, src: Reg) -> MachInst {
        MachInst::SubRR {
            size: S,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        }
    }
    fn xor(dst: Reg, src: Reg) -> MachInst {
        MachInst::XorRR {
            size: S,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        }
    }
    fn mov(dst: Reg, src: Reg) -> MachInst {
        MachInst::MovRR {
            size: S,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        }
    }
    fn to_mem(op: AluOp, base: Reg, src: Reg) -> MachInst {
        MachInst::AluMR {
            op,
            size: S,
            addr: at(base),
            src: Operand::Reg(src),
        }
    }
    /// `insts` followed by a `ret`, folded, without the `ret`.
    fn fold(mut insts: Vec<MachInst>) -> Vec<MachInst> {
        insts.push(MachInst::Ret);
        let mut removed = BTreeSet::new();
        fold_memory_updates(
            &mut insts,
            &BTreeMap::new(),
            Exit::returning(RAX),
            &mut removed,
        );
        insts.pop();
        insts
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !removed.contains(i))
            .map(|(_, inst)| inst)
            .collect()
    }

    use Reg::{RAX, RCX, RDI, RDX, RSI};

    /// A 32-bit operation clears the upper half of its register, which the 64-bit
    /// update of the cell would carry into instead.
    #[test]
    fn an_operation_narrower_than_the_store_stays() {
        let wide_load = MachInst::MovRM {
            size: OpSize::S64,
            dst: Operand::Reg(RCX),
            addr: at(RDI),
        };
        let wide_store = MachInst::MovMR {
            size: OpSize::S64,
            addr: at(RDI),
            src: Operand::Reg(RCX),
        };
        let insts = vec![wide_load, add(RCX, RSI), wide_store];
        assert_eq!(fold(insts.clone()), insts);
    }

    fn constant_store(size: OpSize, k: i64) -> Vec<MachInst> {
        let mov = MachInst::MovRI {
            size,
            dst: Operand::Reg(RCX),
            imm: k,
        };
        let store = MachInst::MovMR {
            size,
            addr: at(RDI),
            src: Operand::Reg(RCX),
        };
        vec![mov, store]
    }

    #[test]
    fn a_stored_constant_is_the_immediate() {
        let stored = |size, imm| MachInst::MovMI {
            size,
            addr: at(RDI),
            imm,
        };
        assert_eq!(fold(constant_store(S, 7)), [stored(S, 7)]);
        assert_eq!(fold(vec![xor(RCX, RCX), store(RDI, RCX)]), [stored(S, 0)]);
    }

    #[test]
    fn a_constant_read_again_or_too_wide_keeps_its_register() {
        let wide = constant_store(OpSize::S64, 1 << 40);
        assert_eq!(fold(wide.clone()), wide);
        let mut read_after = constant_store(S, 7);
        read_after.push(add(RAX, RCX));
        assert_eq!(fold(read_after.clone()), read_after);
        let mut read_between = constant_store(S, 7);
        read_between.insert(1, add(RAX, RCX));
        assert_eq!(fold(read_between.clone()), read_between);
    }

    #[test]
    fn load_op_store_becomes_one_instruction() {
        assert_eq!(
            fold(vec![load(RCX, RDI), sub(RCX, RSI), store(RDI, RCX)]),
            [to_mem(AluOp::Sub, RDI, RSI)]
        );
    }

    #[test]
    fn the_loaded_value_may_be_either_operand_of_a_commutative_op() {
        assert_eq!(
            fold(vec![load(RDX, RDI), add(RCX, RDX), store(RDI, RCX)]),
            [to_mem(AluOp::Add, RDI, RCX)]
        );
        // `x - [m]` is not `[m] - x`.
        let insts = vec![load(RDX, RDI), sub(RCX, RDX), store(RDI, RCX)];
        assert_eq!(fold(insts.clone()), insts);
    }

    #[test]
    fn an_increment_becomes_an_immediate() {
        let inc = MachInst::Inc {
            size: S,
            dst: Operand::Reg(RCX),
        };
        assert_eq!(
            fold(vec![load(RCX, RDI), inc, store(RDI, RCX)]),
            [MachInst::AluMI {
                op: AluOp::Add,
                size: S,
                addr: at(RDI),
                imm: 1
            }]
        );
    }

    /// RAX is the return value, so it is live after the store.
    #[test]
    fn a_value_read_after_the_store_stays_in_its_register() {
        let insts = vec![load(RAX, RDI), add(RAX, RSI), store(RDI, RAX)];
        assert_eq!(fold(insts.clone()), insts);
    }

    #[test]
    fn a_load_does_not_move_past_a_store_or_a_new_address() {
        let insts = vec![
            load(RCX, RDI),
            store(RSI, RDX),
            add(RCX, RSI),
            store(RDI, RCX),
        ];
        assert_eq!(fold(insts.clone()), insts);
        let insts = vec![
            load(RCX, RDI),
            mov(RDI, RSI),
            add(RCX, RSI),
            store(RDI, RCX),
        ];
        assert_eq!(fold(insts.clone()), insts);
    }

    /// The addend is overwritten before the store, where the fold would read it.
    #[test]
    fn an_addend_overwritten_before_the_store_blocks_the_fold() {
        let insts = vec![
            load(RCX, RDI),
            add(RCX, RSI),
            mov(RSI, RDX),
            store(RDI, RCX),
            mov(RAX, RSI),
        ];
        assert_eq!(fold(insts.clone()), insts);
    }

    /// Moving the `add` down to the store would leave the `cmp`'s flags stale.
    #[test]
    fn a_flag_write_before_the_store_blocks_the_fold() {
        let cmp = MachInst::CmpRR {
            size: S,
            dst: Operand::Reg(RSI),
            src: Operand::Reg(RDX),
        };
        let insts = vec![load(RCX, RDI), add(RCX, RSI), cmp, store(RDI, RCX)];
        assert_eq!(fold(insts.clone()), insts);
    }

    /// The register the cell was loaded into is read again, so the load stays.
    #[test]
    fn a_loaded_value_read_after_the_store_is_kept() {
        let insts = vec![
            load(RSI, RDI),
            add(RCX, RSI),
            store(RDI, RCX),
            mov(RAX, RSI),
        ];
        assert_eq!(fold(insts.clone()), insts);
    }

    /// The load overwrites its own address, so the store names another cell.
    #[test]
    fn a_store_through_the_loaded_value_is_kept() {
        let insts = vec![load(RDI, RDI), add(RSI, RDI), store(RDI, RSI)];
        assert_eq!(fold(insts.clone()), insts);
    }

    fn movd(src: Reg) -> MachInst {
        MachInst::MovdToXmm {
            dst: Operand::Reg(Reg::XMM0),
            src: Operand::Reg(src),
        }
    }

    #[test]
    fn a_load_only_a_vector_register_wants_goes_straight_there() {
        let folded = fold(vec![load(Reg::RCX, Reg::RDI), movd(Reg::RCX)]);
        let expected = MachInst::MovssRM {
            dst: Operand::Reg(Reg::XMM0),
            addr: at(Reg::RDI),
        };
        assert_eq!(folded, vec![expected]);

        let mut wide = load(Reg::RCX, Reg::RDI);
        if let MachInst::MovRM { size, .. } = &mut wide {
            *size = OpSize::S64;
        }
        let movq = MachInst::MovqToXmm {
            dst: Operand::Reg(Reg::XMM0),
            src: Operand::Reg(Reg::RCX),
        };
        let expected = MachInst::MovsdRM {
            dst: Operand::Reg(Reg::XMM0),
            addr: at(Reg::RDI),
        };
        assert_eq!(fold(vec![wide.clone(), movq]), vec![expected]);
        // `movd` of a value loaded 64 bits wide reads half of it.
        let mixed = vec![wide, movd(Reg::RCX)];
        assert_eq!(fold(mixed.clone()), mixed);
    }

    #[test]
    fn a_lane_only_memory_wants_goes_straight_there() {
        let lane = Operand::Reg(Reg::XMM3);
        let take = MachInst::MovdFromXmm {
            dst: Operand::Reg(Reg::RCX),
            src: lane.clone(),
        };
        let shuffle = |dst| MachInst::Pshufd {
            dst: Operand::Reg(dst),
            src: lane.clone(),
            imm: 1,
        };
        let put = store(Reg::RDI, Reg::RCX);
        let expected = MachInst::MovssMR {
            addr: at(Reg::RDI),
            src: lane.clone(),
        };
        let apart = vec![take.clone(), shuffle(Reg::XMM1), put.clone()];
        assert_eq!(fold(apart), vec![shuffle(Reg::XMM1), expected]);

        let lane_overwritten = vec![take.clone(), shuffle(Reg::XMM3), put.clone()];
        assert_eq!(fold(lane_overwritten.clone()), lane_overwritten);
        let read_again = vec![take.clone(), put, mov(Reg::RAX, Reg::RCX)];
        assert_eq!(fold(read_again.clone()), read_again);
        let through_the_lane = vec![take, store(Reg::RCX, Reg::RCX)];
        assert_eq!(fold(through_the_lane.clone()), through_the_lane);
    }

    #[test]
    fn a_scalar_float_operation_takes_its_load() {
        let xmm = |r| Operand::Reg(r);
        let load = |dst, base| MachInst::MovsdRM {
            dst: xmm(dst),
            addr: at(base),
        };
        let sub = |dst, src| MachInst::SubsdRR {
            dst: xmm(dst),
            src: xmm(src),
        };
        let folded = MachInst::FloatRM {
            op: FloatOp::Sub,
            double: true,
            dst: xmm(Reg::XMM0),
            addr: at(Reg::RDI),
        };
        assert_eq!(
            fold(vec![load(Reg::XMM1, Reg::RDI), sub(Reg::XMM0, Reg::XMM1)]),
            vec![folded]
        );
        // The first operand is the one written, so its load has to stay.
        let first = vec![load(Reg::XMM0, Reg::RDI), sub(Reg::XMM0, Reg::XMM1)];
        assert_eq!(fold(first.clone()), first);
        let stored_between = vec![
            load(Reg::XMM1, Reg::RDI),
            store(Reg::RSI, Reg::RDX),
            sub(Reg::XMM0, Reg::XMM1),
        ];
        assert_eq!(fold(stored_between.clone()), stored_between);
        // An `f32` load leaves zeros where an `f64` operation reads.
        let narrow = vec![
            MachInst::MovssRM {
                dst: xmm(Reg::XMM1),
                addr: at(Reg::RDI),
            },
            sub(Reg::XMM0, Reg::XMM1),
        ];
        assert_eq!(fold(narrow.clone()), narrow);
    }

    #[test]
    fn a_load_stays_where_its_register_is_read_again_or_memory_changes() {
        let read_again = vec![
            load(Reg::RCX, Reg::RDI),
            movd(Reg::RCX),
            store(Reg::RSI, Reg::RCX),
        ];
        assert_eq!(fold(read_again.clone()), read_again);
        let written_between = vec![
            load(Reg::RCX, Reg::RDI),
            store(Reg::RSI, Reg::RDX),
            movd(Reg::RCX),
        ];
        assert_eq!(fold(written_between.clone()), written_between);
    }
}
