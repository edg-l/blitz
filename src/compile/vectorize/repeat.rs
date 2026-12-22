//! More than one vector per test of the counter.
//!
//! ```text
//! H(v): if v < bound goto B else X       H(v): if v < bound goto B else X
//! B: work(v)                         =>  B: work(v); work(v + 4); work(v + 8); work(v + 12)
//!    jump H(v + 4)                          jump H(v + 16)
//! ```
//!
//! A vector body is often shorter than the test and the jump around it are slow. Only a
//! loop whose number of vectors is a constant the copies divide is taken: the test then
//! skips no iteration it would have caught, and no loop is needed for a remainder.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::compile::copy_loop::{MAX_COPIED_OPS, definitions, name_results, rebuild_op};
use crate::compile::indvar::rebuild_at_entry;
use crate::egraph::EGraph;
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::ClassId;

/// The most vectors done per test. Eight gain another 1% to 4% on short bodies and cost 15%
/// where a body's constants no longer fit in the registers.
const MAX_COPIES: i64 = 4;

/// Returns how many copies a loop of `vectors` whole vectors takes, each of `ops`
/// operations, or 1. The copies divide the loop, leave it at least two rounds and hold no
/// more than [`MAX_COPIED_OPS`].
pub(super) fn copies(vectors: i64, ops: usize) -> i64 {
    let fits =
        |n: &i64| vectors % n == 0 && vectors >= 2 * n && ops * (*n as usize) <= MAX_COPIED_OPS;
    [MAX_COPIES, MAX_COPIES / 2]
        .into_iter()
        .find(fits)
        .unwrap_or(1)
}

/// Makes the one body block of the vector loop at `header` do the work of `copies`, or
/// returns `None` and leaves the loop as it is.
pub(super) fn repeat(
    func: &mut Function,
    egraph: &mut EGraph,
    header: BlockId,
    copies: i64,
) -> Option<()> {
    let at = |id| func.blocks.iter().position(|b| b.id == id);
    let header_idx = at(header)?;
    let Some(EffectfulOp::Branch { bb_true, .. }) = func.blocks[header_idx].ops.last() else {
        return None;
    };
    let body_idx = at(*bb_true)?;
    let defined = definitions(func, egraph, &BTreeSet::from([header_idx, body_idx]))?;
    let source = func.blocks[body_idx].clone();
    let (last, work) = source.ops.split_last()?;
    let EffectfulOp::Jump { args, .. } = last else {
        return None;
    };
    let mut ops = work.to_vec();
    let mut next: Vec<ClassId> = args.class_ids().collect();
    let mut uid = egraph.fresh_effect_uid();
    for _ in 1..copies {
        let mut names: BTreeMap<ClassId, ClassId> = BTreeMap::new();
        for (i, &value) in next.iter().enumerate() {
            if let Some(param) = egraph.block_param_class(header, i as u32) {
                names.insert(param, egraph.find_immutable(value));
            }
        }
        name_results(egraph, &source, &mut uid, &mut names);
        let mut memo = HashMap::new();
        let mut rebuild =
            |egraph: &mut EGraph, c| rebuild_at_entry(egraph, c, &names, &defined, &mut memo);
        for op in work {
            let mut op = op.clone();
            rebuild_op(egraph, &mut op, &mut rebuild)?;
            ops.push(op);
        }
        let mut end = last.clone();
        rebuild_op(egraph, &mut end, &mut rebuild)?;
        if let EffectfulOp::Jump { args, .. } = &end {
            next = args.class_ids().collect();
        }
    }
    ops.push(EffectfulOp::Jump {
        target: header,
        args: TermArgs::Classes(next),
    });
    func.blocks[body_idx].ops = ops;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_copies_divide_the_loop_and_leave_it_a_loop() {
        assert_eq!(copies(128, 2), 4);
        assert_eq!(copies(8, 2), 4);
        assert_eq!(copies(4, 2), 2);
        assert_eq!(copies(6, 2), 2);
        assert_eq!(copies(7, 2), 1);
        assert_eq!(copies(2, 2), 1);
        assert_eq!(copies(128, 17), 2);
        assert_eq!(copies(128, 33), 1);
    }
}
