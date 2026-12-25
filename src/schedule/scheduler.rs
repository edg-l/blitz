//! An instruction with its registers named, and a block of them before its order is
//! decided (`compile::order`).

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::{VReg, VRegInst};
use crate::ir::op::{Op, PureOp};
use crate::ir::source::Line;

/// A single scheduled instruction.
#[derive(Clone, Debug)]
pub struct ScheduledInst {
    pub op: Op,
    pub dst: VReg,
    pub operands: Vec<VReg>,
    /// The source line it computes for. What the allocator adds is for none.
    pub line: Line,
}

/// A block's instructions in the order linearization emitted them, which
/// already puts every definition before its uses (`extract::to_vreg_insts`).
///
/// A division's projections follow it directly, because they copy its results out of
/// RAX and RDX, which nothing in between may overwrite.
pub fn schedule_in_order(insts: &[VRegInst]) -> Vec<ScheduledInst> {
    let to_scheduled = |inst: &VRegInst| ScheduledInst {
        op: inst.op.clone(),
        dst: inst.dst,
        operands: inst.operands.iter().flatten().copied().collect(),
        line: inst.line,
    };
    let is_projection = |op: &Op| matches!(op, Op::Pure(PureOp::Proj0 | PureOp::Proj1));
    let divisions: BTreeSet<VReg> = insts
        .iter()
        .filter(|inst| inst.op.uses_rax_rdx())
        .map(|inst| inst.dst)
        .collect();
    let projects_division = |inst: &VRegInst| {
        is_projection(&inst.op)
            && inst
                .operands
                .first()
                .copied()
                .flatten()
                .is_some_and(|v| divisions.contains(&v))
    };

    let mut projections: BTreeMap<Option<VReg>, Vec<&VRegInst>> = BTreeMap::new();
    for inst in insts.iter().filter(|inst| projects_division(inst)) {
        projections.entry(inst.operands[0]).or_default().push(inst);
    }

    let mut out = Vec::with_capacity(insts.len());
    for inst in insts {
        if projects_division(inst) {
            continue;
        }
        out.push(to_scheduled(inst));
        if inst.op.uses_rax_rdx() {
            let of_it = projections.get(&Some(inst.dst)).into_iter().flatten();
            out.extend(of_it.map(|p| to_scheduled(p)));
        }
    }
    debug_assert_eq!(
        out.len(),
        insts.len(),
        "a projection of a division not in this block"
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::op::MachOp;
    use crate::ir::types::Type;

    fn iconst_inst(dst: u32) -> VRegInst {
        VRegInst {
            dst: VReg(dst),
            op: Op::Pure(PureOp::Iconst(dst as i64, Type::I64)),
            operands: vec![],
            line: Line::NONE,
        }
    }

    /// The in-order schedule keeps linearization's order, except that a
    /// division's projections move up to follow it directly: an add placed
    /// between them would be free to take RAX or RDX.
    #[test]
    fn in_order_schedule_keeps_division_projections_adjacent() {
        let inst = |dst: u32, op: Op, operands: &[u32]| VRegInst {
            dst: VReg(dst),
            op,
            operands: operands.iter().map(|&v| Some(VReg(v))).collect(),
            line: Line::NONE,
        };
        let insts = vec![
            iconst_inst(0),
            iconst_inst(1),
            inst(2, Op::Mach(MachOp::X86Idiv(Type::I32)), &[0, 1]),
            inst(3, Op::Mach(MachOp::X86Add), &[0, 1]),
            inst(4, Op::Pure(PureOp::Proj0), &[2]),
            inst(5, Op::Pure(PureOp::Proj1), &[2]),
            inst(6, Op::Mach(MachOp::X86Add), &[4, 5]),
        ];
        let order: Vec<u32> = schedule_in_order(&insts).iter().map(|i| i.dst.0).collect();
        assert_eq!(order, vec![0, 1, 2, 4, 5, 3, 6]);
    }
}
