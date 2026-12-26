//! Which register file each op writes and reads.
//!
//! Every match lists its ops, so a new op does not compile until its classes
//! are stated.

use super::{MachOp, Op, PseudoOp, PureOp};
use crate::ir::vector::VecOp;
use crate::x86::reg::RegClass::{self, GPR, XMM};

impl Op {
    /// Returns the class of the register the result lives in.
    ///
    /// An op that writes only EFLAGS, or nothing, answers `GPR`:
    /// [`Op::produces_flags`] and [`Op::has_no_result`] are asked first.
    pub fn result_reg_class(&self) -> RegClass {
        match self {
            Op::Pure(op) => op.result_reg_class(),
            Op::Mach(op) => op.reg_classes().1,
            Op::Pseudo(op) => op.result_reg_class(),
        }
    }

    /// Returns the class every operand is read from, or `None` when the op says
    /// nothing about it, because its operands are of mixed classes.
    ///
    /// This is not the result's class: `cvtsi2sd`, `ucomisd` and `movq` read one
    /// file and write the other, and a load of a float reads an address.
    pub fn operand_reg_class(&self) -> Option<RegClass> {
        match self {
            Op::Pure(op) => op.operand_reg_class(),
            Op::Mach(op) => Some(op.reg_classes().0),
            Op::Pseudo(op) => op.operand_reg_class(),
        }
    }
}

impl MachOp {
    /// Returns the classes of the operands and of the result.
    fn reg_classes(&self) -> (RegClass, RegClass) {
        match self {
            MachOp::X86Add
            | MachOp::X86Sub
            | MachOp::X86And
            | MachOp::X86Or
            | MachOp::X86Xor
            | MachOp::X86Shl
            | MachOp::X86Sar
            | MachOp::X86Shr
            | MachOp::X86Rol
            | MachOp::X86Bswap
            | MachOp::X86Adc
            | MachOp::X86Sbb
            | MachOp::X86AdcI(_)
            | MachOp::X86SbbI(_)
            | MachOp::X86CmpI { .. }
            | MachOp::X86Test { .. }
            | MachOp::X86TestI { .. }
            | MachOp::X86Lookup(_)
            | MachOp::X86AddI(_)
            | MachOp::X86SubI(_)
            | MachOp::X86ImulI(_)
            | MachOp::X86BitScan(_)
            | MachOp::X86Bits(_)
            | MachOp::X86AndI(_)
            | MachOp::X86OrI(_)
            | MachOp::X86XorI(_)
            | MachOp::X86Neg
            | MachOp::X86ShlImm(_)
            | MachOp::X86ShrImm(_)
            | MachOp::X86SarImm(_)
            | MachOp::X86RolImm(_)
            | MachOp::X86ShldImm(_)
            | MachOp::X86Bts
            | MachOp::X86Btr
            | MachOp::X86Btc
            | MachOp::X86BtsI(_)
            | MachOp::X86BtrI(_)
            | MachOp::X86BtcI(_)
            | MachOp::X86Lea2
            | MachOp::X86Lea3 { .. }
            | MachOp::X86Lea4 { .. }
            | MachOp::X86Imul3
            | MachOp::X86Idiv(_)
            | MachOp::X86Div(_)
            | MachOp::X86MulWide { .. }
            | MachOp::X86Cmov(_)
            | MachOp::X86Setcc(_)
            | MachOp::X86SbbSelf(_)
            | MachOp::X86Movsx { .. }
            | MachOp::X86Movzx { .. }
            | MachOp::X86Trunc { .. } => (GPR, GPR),

            MachOp::X86Addsd
            | MachOp::X86Subsd
            | MachOp::X86Mulsd
            | MachOp::X86Divsd
            | MachOp::X86Sqrtsd
            | MachOp::X86Addss
            | MachOp::X86Subss
            | MachOp::X86Mulss
            | MachOp::X86Divss
            | MachOp::X86Sqrtss
            | MachOp::X86Cvtsd2ss
            | MachOp::X86Cvtss2sd => (XMM, XMM),

            MachOp::X86Cvtsi2sd(_) | MachOp::X86Cvtsi2ss(_) => (GPR, XMM),
            MachOp::X86Cvttsd2si(_)
            | MachOp::X86Cvttss2si(_)
            | MachOp::X86Ucomisd
            | MachOp::X86Ucomiss
            | MachOp::X86UcomisdCc(_)
            | MachOp::X86UcomissCc(_) => (XMM, GPR),
            MachOp::X86Bitcast { from, to } => (from.reg_class(), to.reg_class()),
            MachOp::X86Sse(op) => {
                let operands = if op.reads_gpr() { GPR } else { XMM };
                (operands, op.result_type(None).reg_class())
            }
        }
    }
}

impl PureOp {
    fn result_reg_class(&self) -> RegClass {
        match self {
            PureOp::Iconst(_, ty)
            | PureOp::Fconst(_, ty)
            | PureOp::Param(_, ty)
            | PureOp::BlockParam(_, _, ty)
            | PureOp::Sext(ty)
            | PureOp::Zext(ty)
            | PureOp::Trunc(ty)
            | PureOp::Bitcast(ty)
            | PureOp::IntToFloat(ty)
            | PureOp::FloatToInt(ty) => ty.reg_class(),
            PureOp::FloatExt
            | PureOp::FloatTrunc
            | PureOp::Fadd
            | PureOp::Fsub
            | PureOp::Fmul
            | PureOp::Fdiv
            | PureOp::Fsqrt => XMM,
            PureOp::Vec(VecOp::Extract0(_)) => GPR,
            PureOp::Vec(_) => XMM,
            PureOp::Add
            | PureOp::Sub
            | PureOp::Mul
            | PureOp::UDiv
            | PureOp::SDiv
            | PureOp::URem
            | PureOp::SRem
            | PureOp::And
            | PureOp::Or
            | PureOp::Xor
            | PureOp::Shl
            | PureOp::Shr
            | PureOp::Sar
            | PureOp::Icmp(_)
            | PureOp::Fcmp(_)
            // Isel turns a select between floats into one between their bits.
            | PureOp::Select(_)
            // The pairs are an integer result beside its flags or remainder.
            | PureOp::Proj0
            | PureOp::Proj1
            | PureOp::Lookup(_)
            | PureOp::MulHi { .. }
            | PureOp::BitScan(_)
            | PureOp::CountOnes
            | PureOp::MulLow { .. }
            | PureOp::ByteSwap
            | PureOp::Rotl
            | PureOp::ArithFlags(_)
            | PureOp::AddCarry
            | PureOp::SubBorrow
            | PureOp::Addr { .. } => GPR,
        }
    }

    fn operand_reg_class(&self) -> Option<RegClass> {
        match self {
            PureOp::Iconst(..)
            | PureOp::Fconst(..)
            | PureOp::Param(..)
            | PureOp::BlockParam(..)
            | PureOp::Bitcast(_)
            | PureOp::Select(_) => None,
            PureOp::Fcmp(_)
            | PureOp::FloatToInt(_)
            | PureOp::FloatExt
            | PureOp::FloatTrunc
            | PureOp::Fadd
            | PureOp::Fsub
            | PureOp::Fmul
            | PureOp::Fdiv
            | PureOp::Fsqrt => Some(XMM),
            PureOp::Vec(VecOp::Splat(_) | VecOp::Insert0(_)) => Some(GPR),
            PureOp::Vec(_) => Some(XMM),
            PureOp::Add
            | PureOp::Sub
            | PureOp::Mul
            | PureOp::UDiv
            | PureOp::SDiv
            | PureOp::URem
            | PureOp::SRem
            | PureOp::And
            | PureOp::Or
            | PureOp::Xor
            | PureOp::Shl
            | PureOp::Shr
            | PureOp::Sar
            | PureOp::Sext(_)
            | PureOp::Zext(_)
            | PureOp::Trunc(_)
            | PureOp::Icmp(_)
            | PureOp::IntToFloat(_)
            | PureOp::Proj0
            | PureOp::Proj1
            | PureOp::Lookup(_)
            | PureOp::MulHi { .. }
            | PureOp::BitScan(_)
            | PureOp::CountOnes
            | PureOp::MulLow { .. }
            | PureOp::ByteSwap
            | PureOp::Rotl
            | PureOp::ArithFlags(_)
            | PureOp::AddCarry
            | PureOp::SubBorrow
            | PureOp::Addr { .. } => Some(GPR),
        }
    }
}

impl PseudoOp {
    fn result_reg_class(&self) -> RegClass {
        match self {
            PseudoOp::LoadResult(_, ty)
            | PseudoOp::CallResult(_, ty, _)
            | PseudoOp::SecondResult(_, ty, _)
            | PseudoOp::SyncResult(_, _, ty) => ty.reg_class(),
            PseudoOp::XmmSpillLoad(_) => XMM,
            PseudoOp::StackAddr(_)
            | PseudoOp::GlobalAddr(..)
            | PseudoOp::ThreadLocalAddr(..)
            | PseudoOp::SpillLoad(_)
            | PseudoOp::SpillStore(_)
            | PseudoOp::XmmSpillStore(_)
            | PseudoOp::StoreBarrier
            | PseudoOp::SyncBarrier(_)
            | PseudoOp::VoidCallBarrier(..)
            | PseudoOp::TerminatorArgs(_)
            | PseudoOp::BranchCond => GPR,
        }
    }

    fn operand_reg_class(&self) -> Option<RegClass> {
        match self {
            // A load reads an address, whatever it loads.
            PseudoOp::LoadResult(..) | PseudoOp::SpillStore(_) => Some(GPR),
            PseudoOp::XmmSpillStore(_) => Some(XMM),
            PseudoOp::StackAddr(_)
            | PseudoOp::GlobalAddr(..)
            | PseudoOp::ThreadLocalAddr(..)
            | PseudoOp::SpillLoad(_)
            | PseudoOp::XmmSpillLoad(_)
            | PseudoOp::CallResult(..)
            | PseudoOp::SecondResult(..)
            | PseudoOp::VoidCallBarrier(..)
            | PseudoOp::SyncResult(..)
            | PseudoOp::SyncBarrier(_)
            | PseudoOp::StoreBarrier
            | PseudoOp::TerminatorArgs(_)
            | PseudoOp::BranchCond => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;
    use crate::ir::vector::{Lanes, SseOp};

    #[test]
    fn conversions_read_one_file_and_write_the_other() {
        let classes = |op: MachOp| (op.reg_classes().0, op.reg_classes().1);
        assert_eq!(classes(MachOp::X86Cvtsi2sd(Type::I64)), (GPR, XMM));
        assert_eq!(classes(MachOp::X86Cvttsd2si(Type::I64)), (XMM, GPR));
        assert_eq!(classes(MachOp::X86Ucomisd), (XMM, GPR));
        let movq = MachOp::X86Bitcast {
            from: Type::F64,
            to: Type::I64,
        };
        assert_eq!(classes(movq), (XMM, GPR));
        let lanes = Lanes::I32x4;
        assert_eq!(classes(MachOp::X86Sse(SseOp::FromGpr(lanes))), (GPR, XMM));
        assert_eq!(classes(MachOp::X86Sse(SseOp::ToGpr(lanes))), (XMM, GPR));
    }

    #[test]
    fn a_float_load_reads_an_address() {
        let load = Op::Pseudo(PseudoOp::LoadResult(0, Type::F64));
        assert_eq!(load.result_reg_class(), XMM);
        assert_eq!(load.operand_reg_class(), Some(GPR));
    }
}
