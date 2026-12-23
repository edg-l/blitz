//! A block that is the only way into the next becomes one block with it.
//!
//! ```text
//! A: ...; jump B(x)
//! B(v): ...; term       =>    A: ...; term, with `v` and `x` one value
//! ```
//!
//! Instructions are ordered and values are placed one block at a time. A loop's
//! step in a block of its own could never run before the last store of the body,
//! whatever the machine would gain by it.

use std::collections::BTreeMap;

use crate::egraph::EGraph;
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::Function;
use crate::ir::op::PureOp;

use super::cfg::{compute_rpo, predecessor_indices};
use super::licm::ExtraRoots;

/// Joins every such pair, and moves what `extra_roots` has a joined block emit to the
/// block it went into. Returns whether anything changed.
pub(super) fn run_block_join(
    func: &mut Function,
    egraph: &mut EGraph,
    extra_roots: &mut ExtraRoots,
) -> bool {
    let preds = predecessor_indices(func);
    let index: BTreeMap<_, _> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(at, block)| (block.id, at))
        .collect();
    let mut joined = vec![false; func.blocks.len()];
    // Reachable blocks only: a cycle nothing enters could join itself away.
    for block in compute_rpo(func) {
        if joined[block] {
            continue;
        }
        while let Some(EffectfulOp::Jump { target, .. }) = func.blocks[block].ops.last() {
            let next = index[target];
            if next == 0 || next == block || preds[next].len() != 1 {
                break;
            }
            join(func, egraph, block, next);
            let roots = extra_roots.remove(&next).unwrap_or_default();
            if !roots.is_empty() {
                extra_roots.entry(block).or_default().extend(roots);
            }
            joined[next] = true;
        }
    }
    if !joined.contains(&true) {
        return false;
    }
    // A parameter of a block that is gone names nothing, and its class has the argument.
    let gone = func.blocks.iter().zip(&joined).filter(|(_, gone)| **gone);
    egraph.rewrite_block_params(&gone.map(|(block, _)| (block.id, vec![])).collect());
    remove_blocks(func, extra_roots, &joined);
    true
}

/// Moves the ops of `next` to the end of `block`, in place of the jump between them.
fn join(func: &mut Function, egraph: &mut EGraph, block: usize, next: usize) {
    let Some(EffectfulOp::Jump { args, .. }) = func.blocks[block].ops.pop() else {
        unreachable!("only a block that ends in a jump is joined to the next");
    };
    let id = func.blocks[next].id;
    let types = std::mem::take(&mut func.blocks[next].param_types);
    for (at, (ty, arg)) in types.into_iter().zip(args.class_ids()).enumerate() {
        let param = egraph.add_op(PureOp::BlockParam(id, at as u32, ty), &[]);
        egraph.merge(param, arg);
    }
    let ops = std::mem::take(&mut func.blocks[next].ops);
    func.blocks[block].ops.extend(ops);
}

/// Drops the blocks `gone` marks, and renumbers `extra_roots`, which goes by index.
fn remove_blocks(func: &mut Function, extra_roots: &mut ExtraRoots, gone: &[bool]) {
    let mut kept = 0;
    let new_index: Vec<usize> = gone
        .iter()
        .map(|&gone| {
            kept += usize::from(!gone);
            kept.wrapping_sub(1)
        })
        .collect();
    *extra_roots = std::mem::take(extra_roots)
        .into_iter()
        .map(|(at, roots)| (new_index[at], roots))
        .collect();
    let mut at = 0;
    func.blocks.retain(|_| {
        at += 1;
        !gone[at - 1]
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::condcode::CondCode;
    use crate::ir::types::Type;

    /// The blocks left of `func`, as how many ops each has, and the roots.
    fn after(mut func: Function, mut roots: ExtraRoots) -> (Vec<usize>, ExtraRoots, Function) {
        let mut egraph = func.egraph.take().expect("a graph");
        run_block_join(&mut func, &mut egraph, &mut roots);
        super::super::canon::canonicalize_class_refs(&mut func, &egraph);
        func.egraph = Some(egraph);
        let ops = func.blocks.iter().map(|b| b.ops.len()).collect();
        (ops, roots, func)
    }

    #[test]
    fn a_chain_becomes_one_block_and_a_parameter_its_argument() {
        let mut b = FunctionBuilder::new("f", &[Type::I64, Type::I32], &[]);
        let (p, x) = (b.params()[0], b.params()[1]);
        let (second, params) = b.create_block_with_params(&[Type::I32]);
        let third = b.create_block();
        b.jump(second, &[x]);
        b.set_block(second);
        b.store(p, params[0]);
        b.jump(third, &[]);
        b.set_block(third);
        b.ret(None);
        let (ops, _, func) = after(b.finalize().expect("a function"), ExtraRoots::new());
        assert_eq!(ops, [2]);
        let EffectfulOp::Store { val, .. } = &func.blocks[0].ops[0] else {
            panic!("the store comes first");
        };
        let egraph = func.egraph.as_ref().expect("a graph");
        assert_eq!(val.class(), egraph.find_immutable(func.param_class_ids[1]));
    }

    #[test]
    fn a_join_of_two_ways_stays_and_roots_follow_their_block() {
        let mut b = FunctionBuilder::new("f", &[Type::I32], &[]);
        let x = b.params()[0];
        let [yes, tail, no, join] = [(); 4].map(|()| b.create_block());
        let one = b.iconst(1, Type::I32);
        let less = b.icmp(CondCode::Slt, x, one);
        b.branch(less, yes, no, &[], &[]);
        for (block, next) in [(yes, tail), (tail, join), (no, join)] {
            b.set_block(block);
            b.jump(next, &[]);
        }
        b.set_block(join);
        b.ret(None);
        let func = b.finalize().expect("a function");
        let class = func.param_class_ids[0];
        let roots = ExtraRoots::from([(2, vec![class]), (4, vec![class])]);
        let (ops, roots, _) = after(func, roots);
        assert_eq!(ops, [1, 1, 1, 1]);
        assert_eq!(roots.into_keys().collect::<Vec<_>>(), [1, 3]);
    }
}
