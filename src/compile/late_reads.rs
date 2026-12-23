//! Who still needs a value's register without naming the value.
//!
//! Two instructions leave their operand's register in use after them. A truncation emits
//! nothing, so whatever reads its result reads the operand's register. A load folded into
//! the arithmetic that reads it (`emit::mem_fold`) reads its address there and not where
//! the load stood. A value written over the register before that point costs a copy in the
//! first case and the fold in the second.

use std::collections::BTreeMap;

use crate::egraph::extract::VReg;
use crate::ir::effectful::{EffOperand, EffectfulOp};
use crate::ir::op::{MachOp, Op};

/// The instructions and effectful ops of one block that read each VReg, those that read
/// it only through its register included.
#[derive(Default)]
pub(crate) struct LateReads {
    insts: BTreeMap<VReg, Vec<VReg>>,
    last_barrier: BTreeMap<VReg, usize>,
}

impl LateReads {
    /// Reads `insts`, a block's instructions as each one's op, result and operands in
    /// definition order, and `effectful`, its effectful ops without the terminator.
    pub(crate) fn of<'a>(
        insts: impl DoubleEndedIterator<Item = (&'a Op, VReg, Vec<VReg>)>,
        effectful: &[EffectfulOp],
    ) -> Self {
        let mut reads = Self::default();
        for (barrier, op) in effectful.iter().enumerate() {
            for vreg in operands(op).into_iter().flat_map(EffOperand::role_vregs) {
                reads.last_barrier.insert(vreg, barrier);
            }
        }
        let insts: Vec<_> = insts.collect();
        for (_, dst, operands) in &insts {
            for &operand in operands {
                reads.insts.entry(operand).or_default().push(*dst);
            }
        }
        for op in effectful {
            if let Some(reader) = reads.folds_into(op, &insts) {
                for vreg in operands(op).into_iter().flat_map(EffOperand::role_vregs) {
                    reads.insts.entry(vreg).or_default().push(reader);
                }
            }
        }
        // Last first, so a truncation of a truncation has its readers by then.
        for (op, dst, operands) in insts.iter().rev() {
            if matches!(op, Op::Mach(MachOp::X86Trunc { .. })) {
                reads.pass_on(*dst, operands[0]);
            }
        }
        reads
    }

    /// The results of the instructions that read `vreg`.
    pub(crate) fn insts(&self, vreg: VReg) -> &[VReg] {
        self.insts.get(&vreg).map_or(&[], Vec::as_slice)
    }

    /// The last effectful op that reads `vreg`, by its position in the block.
    pub(crate) fn last_barrier(&self, vreg: VReg) -> Option<usize> {
        self.last_barrier.get(&vreg).copied()
    }

    /// Counts every reader of `from` as one of `to`.
    fn pass_on(&mut self, from: VReg, to: VReg) {
        let readers = self.insts(from).to_vec();
        self.insts.entry(to).or_default().extend(readers);
        if let Some(barrier) = self.last_barrier(from) {
            let last = self.last_barrier.entry(to).or_insert(barrier);
            *last = (*last).max(barrier);
        }
    }

    /// The instruction the load `op` can become an operand of.
    fn folds_into(&self, op: &EffectfulOp, insts: &[(&Op, VReg, Vec<VReg>)]) -> Option<VReg> {
        let EffectfulOp::Load { result, .. } = op else {
            return None;
        };
        let [reader] = self.insts(result.vreg()?) else {
            return None;
        };
        let (op, ..) = insts.iter().find(|(_, dst, _)| dst == reader)?;
        op.is_scalar_float_arithmetic().then_some(*reader)
    }
}

/// What an effectful op reads.
pub(super) fn operands(op: &EffectfulOp) -> Vec<&EffOperand> {
    match op {
        EffectfulOp::Load { addr, .. } => vec![addr],
        EffectfulOp::Store { addr, val, .. } => vec![addr, val],
        EffectfulOp::Sync { args, .. } | EffectfulOp::Call { args, .. } => args.iter().collect(),
        EffectfulOp::Branch { .. } | EffectfulOp::Jump { .. } | EffectfulOp::Ret { .. } => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::op::ClassId;
    use crate::ir::types::Type;
    use crate::test_utils::inst;

    fn at(vreg: u32) -> EffOperand {
        EffOperand::Committed {
            class: ClassId(vreg),
            vreg: VReg(vreg),
        }
    }

    fn reads(insts: &[(Op, u32, &[u32])], effectful: &[EffectfulOp]) -> LateReads {
        let insts: Vec<_> = insts
            .iter()
            .map(|(op, dst, operands)| inst(op.clone(), *dst, operands))
            .collect();
        let each = insts.iter().map(|i| (&i.op, i.dst, i.operands.clone()));
        LateReads::of(each, effectful)
    }

    #[test]
    fn a_stored_truncation_reads_the_whole_value() {
        let trunc = Op::Mach(MachOp::X86Trunc {
            from: Type::I64,
            to: Type::I32,
        });
        let mut store = crate::test_utils::store(ClassId(0), ClassId(2), Type::I32);
        if let EffectfulOp::Store { addr, val, .. } = &mut store {
            (*addr, *val) = (at(0), at(2));
        }
        let reads = reads(&[(trunc, 2, &[1])], &[store]);
        assert_eq!(reads.last_barrier(VReg(1)), Some(0));
    }

    #[test]
    fn only_a_load_that_folds_keeps_its_address() {
        for (op, readers) in [(MachOp::X86Addsd, vec![VReg(3)]), (MachOp::X86Add, vec![])] {
            let mut load = crate::test_utils::load(ClassId(0), Type::F64, ClassId(1));
            if let EffectfulOp::Load { addr, result, .. } = &mut load {
                (*addr, *result) = (at(0), at(1));
            }
            let reads = reads(&[(Op::Mach(op), 3, &[2, 1])], &[load]);
            assert_eq!(reads.insts(VReg(0)), readers);
        }
    }
}
