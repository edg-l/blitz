//! A constant a loop passes on its way out is loaded on the way out.
//!
//! ```text
//! H: branch i < n -> body, X(-1)       H: branch i < n -> body, E
//!                                 =>   E: jump X(-1)
//! ```
//!
//! What a branch passes along an edge is computed before the branch, whichever way it goes.
//! In a loop that is once a round, for a value read once. A variable's own constant does
//! better: `idx = -1` before a search is a constant after it, on the edge where nothing was
//! found. With a block of its own the edge computes what it passes when it is taken.
//!
//! An edge that passes no constant keeps its place. What it passes is a value the loop holds
//! in a register already.
//!
//! Runs after the loop passes, which look for one block after the loop, and after range
//! checks, which compare the edges of two branches.

use crate::egraph::EGraph;
use crate::ir::effectful::{EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};

use super::barrier::{terminator_edges, terminator_edges_mut};
use super::cfg::{block_id_to_idx, block_loop_depths};

/// Gives every such edge its block. Returns whether there was one.
pub(super) fn run_exit_edges(func: &mut Function, egraph: &EGraph) -> bool {
    let depths = block_loop_depths(func);
    let index = block_id_to_idx(func);
    let blocks = func.blocks.len();
    for b in 0..blocks {
        let Some(branch @ EffectfulOp::Branch { .. }) = func.blocks[b].ops.last() else {
            continue;
        };
        let leaves: Vec<bool> = terminator_edges(branch)
            .iter()
            .map(|(target, args)| {
                let passes_constant = |c| egraph.get_constant(c).is_some();
                depths[index[target]] < depths[b] && args.class_ids().any(passes_constant)
            })
            .collect();
        for (side, _) in leaves.iter().enumerate().filter(|&(_, &leaves)| leaves) {
            let id = func.fresh_block_id();
            let branch = func.blocks[b].ops.last_mut().expect("it branches");
            let (target, args) = {
                let (target, args) = terminator_edges_mut(branch).swap_remove(side);
                (target, std::mem::replace(args, TermArgs::classes([])))
            };
            let EffectfulOp::Branch {
                bb_true, bb_false, ..
            } = branch
            else {
                unreachable!("only branches are looked at");
            };
            *(if side == 0 { bb_true } else { bb_false }) = id;
            let mut exit = BasicBlock::new(id, Vec::new());
            exit.ops.push(EffectfulOp::Jump { target, args });
            func.blocks.push(exit);
        }
    }
    func.blocks.len() > blocks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::condcode::CondCode;
    use crate::ir::types::Type;

    /// `for (i = 0; i < p0; i++) {}`, leaving with -1 or, unless `constant`, with `p0`.
    /// Returns how many blocks the pass added.
    fn blocks_added(constant: bool) -> usize {
        let one = [Type::I32];
        let mut b = FunctionBuilder::new("f", &one, &one);
        let n = b.params()[0];
        let (header, i) = b.create_block_with_params(&one);
        let (exit, result) = b.create_block_with_params(&one);
        let body = b.create_block();
        let zero = b.iconst(0, Type::I32);
        b.jump(header, &[zero]);
        b.set_block(header);
        let passed = if constant { b.iconst(-1, Type::I32) } else { n };
        let more = b.icmp(CondCode::Slt, i[0], n);
        b.branch(more, body, exit, &[], &[passed]);
        b.set_block(body);
        let step = b.iconst(1, Type::I32);
        let next = b.add(i[0], step);
        b.jump(header, &[next]);
        b.set_block(exit);
        b.ret(Some(result[0]));
        let mut func = b.finalize().expect("a counted loop");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        let before = func.blocks.len();
        let changed = run_exit_edges(&mut func, &egraph);
        assert_eq!(changed, func.blocks.len() > before);
        func.blocks.len() - before
    }

    #[test]
    fn a_constant_gets_a_block_on_the_way_out() {
        assert_eq!(blocks_added(true), 1);
    }

    #[test]
    fn a_value_the_loop_holds_keeps_its_edge() {
        assert_eq!(blocks_added(false), 0);
    }
}
