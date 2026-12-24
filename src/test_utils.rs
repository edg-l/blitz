//! What the unit tests share.

use std::process::Command;

use crate::egraph::extract::VReg;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, MachOp, Op, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::schedule::scheduler::ScheduledInst;

/// Whether a tool is on the `PATH`. A test that needs a missing one is skipped.
pub(crate) fn has_tool(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .output()
        .is_ok_and(|o| o.status.success())
}

// Constructors for what a test does not care about every field of. A field added to one
// of these types is filled in here and nowhere else.

pub(crate) fn load(addr: ClassId, ty: Type, result: ClassId) -> EffectfulOp {
    EffectfulOp::Load {
        addr: EffOperand::Class(addr),
        ty,
        result: EffOperand::Class(result),
        within: None,
        line: Line::NONE,
    }
}

pub(crate) fn store(addr: ClassId, val: ClassId, ty: Type) -> EffectfulOp {
    EffectfulOp::Store {
        addr: EffOperand::Class(addr),
        val: EffOperand::Class(val),
        ty,
        line: Line::NONE,
    }
}

pub(crate) fn ret() -> EffectfulOp {
    EffectfulOp::Ret {
        vals: vec![],
        line: Line::NONE,
    }
}

pub(crate) fn ret_value(val: ClassId) -> EffectfulOp {
    EffectfulOp::Ret {
        vals: vec![EffOperand::Class(val)],
        line: Line::NONE,
    }
}

pub(crate) fn jump(target: BlockId) -> EffectfulOp {
    EffectfulOp::Jump {
        target,
        args: TermArgs::default(),
    }
}

/// A branch on `cond` being true that passes nothing.
pub(crate) fn branch(cond: ClassId, bb_true: BlockId, bb_false: BlockId) -> EffectfulOp {
    EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc: CondCode::Ne,
        bb_true,
        bb_false,
        true_args: TermArgs::default(),
        false_args: TermArgs::default(),
        line: Line::NONE,
    }
}

pub(crate) fn inst(op: Op, dst: u32, operands: &[u32]) -> ScheduledInst {
    ScheduledInst {
        op,
        dst: VReg(dst),
        operands: operands.iter().copied().map(VReg).collect(),
        line: Line::NONE,
    }
}

pub(crate) fn iconst_inst(dst: u32, val: i64) -> ScheduledInst {
    inst(Op::Pure(PureOp::Iconst(val, Type::I64)), dst, &[])
}

pub(crate) fn add_inst(dst: u32, a: u32, b: u32) -> ScheduledInst {
    inst(Op::Mach(MachOp::X86Add), dst, &[a, b])
}

/// An instruction that reads `src` and has no machine form of its own.
pub(crate) fn use_inst(dst: u32, src: u32) -> ScheduledInst {
    inst(Op::Pure(PureOp::Proj0), dst, &[src])
}

/// A function of those blocks that takes and returns nothing.
pub(crate) fn function(name: &str, blocks: Vec<BasicBlock>) -> Function {
    let mut func = Function::new(name, vec![], vec![]);
    func.next_block_id = blocks.iter().map(|block| block.id + 1).max().unwrap_or(0);
    func.blocks = blocks;
    func
}
