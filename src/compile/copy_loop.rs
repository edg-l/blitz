//! What copying the blocks of a loop takes: a name for everything a block
//! defines, and operations that read the copy's names.

use std::collections::{BTreeMap, BTreeSet};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;

/// The most memory accesses, calls and branches the copies of one loop may
/// hold. Jumps are free: they lay out as fallthroughs or merge into the branch
/// before them.
pub(super) const MAX_COPIED_OPS: usize = 64;

/// Every class a block of the loop defines, or `None` when two define the same
/// one: a copy could not tell whose it reads.
pub(super) fn definitions(
    func: &Function,
    egraph: &EGraph,
    body: &BTreeSet<usize>,
) -> Option<BTreeSet<ClassId>> {
    let mut defined = BTreeSet::new();
    let mut define = |c: ClassId| defined.insert(egraph.find_immutable(c));
    for &b in body {
        let block = &func.blocks[b];
        let fresh = egraph.block_params_of(block.id).all(|(_, c)| define(c))
            && block.ops.iter().all(|op| match op {
                EffectfulOp::Load { result, .. } => define(result.class()),
                EffectfulOp::Call { results, .. } => results.iter().all(|r| define(r.class())),
                _ => true,
            });
        if !fresh {
            return None;
        }
    }
    Some(defined)
}

/// Gives each load and call result of `block` a new class in `names`, numbering
/// the effects from `uid` on.
pub(super) fn name_results(
    egraph: &mut EGraph,
    block: &BasicBlock,
    uid: &mut u32,
    names: &mut BTreeMap<ClassId, ClassId>,
) {
    for op in &block.ops {
        let (results, is_load) = match op {
            EffectfulOp::Load { result, .. } => (vec![result.class()], true),
            EffectfulOp::Call { results, .. } => {
                (results.iter().map(|r| r.class()).collect(), false)
            }
            _ => continue,
        };
        for class in results {
            let class = egraph.find_immutable(class);
            let ty = egraph.class(class).ty.clone();
            let op = if is_load {
                PseudoOp::LoadResult(*uid, ty)
            } else {
                PseudoOp::CallResult(*uid, ty)
            };
            *uid += 1;
            names.insert(class, leaf(egraph, Op::Pseudo(op)));
        }
    }
}

/// Replaces every class `op` names by what `rebuild` makes of it.
pub(super) fn rebuild_op(
    egraph: &mut EGraph,
    op: &mut EffectfulOp,
    rebuild: &mut impl FnMut(&mut EGraph, ClassId) -> Option<ClassId>,
) -> Option<()> {
    let mut ok = true;
    op.for_each_class_id_mut(|c| {
        if *c == ClassId::NONE || !ok {
            return;
        }
        match rebuild(egraph, *c) {
            Some(rebuilt) => *c = rebuilt,
            None => ok = false,
        }
    });
    ok.then_some(())
}

pub(super) fn leaf(egraph: &mut EGraph, op: Op) -> ClassId {
    egraph.add(ENode {
        op,
        children: smallvec![],
    })
}

pub(super) fn param(egraph: &mut EGraph, block: BlockId, index: u32, ty: Type) -> ClassId {
    leaf(egraph, Op::Pure(PureOp::BlockParam(block, index, ty)))
}
