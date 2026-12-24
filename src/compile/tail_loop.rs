//! A self tail call becomes a loop.
//!
//! `return f(n - 1, acc + n)` inside `f` runs the body again on new parameter values.
//! The body moves behind a fresh entry block, its first block takes the function's
//! parameters as block parameters, and each such call becomes a jump to that block.
//!
//! This runs before inlining. The loop is then visible to every loop pass, and a
//! function that called only itself is no longer recursive, which is what the inliner
//! refuses.
//!
//! The iterations share one frame, so a function whose frame escapes keeps its calls:
//! see `tail_call`.

use crate::egraph::egraph::EGraph;
use crate::inline::remap::RemapContext;
use crate::ir::call_conv::ArgType;
use crate::ir::effectful::{BlockId, Callee, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, PureOp};
use crate::ir::types::Type;
use crate::trace;

use super::escape::frame_is_needed;
use super::tail_call::returns_call_result;

/// Turns every self tail call of `func` into a jump. Returns whether there was one.
pub(super) fn run_tail_loop(func: &mut Function) -> bool {
    let Some(egraph) = func.egraph.as_ref() else {
        return false;
    };
    let calls: Vec<usize> = (0..func.blocks.len())
        .filter(|&block| is_self_tail_call(func, egraph, &func.blocks[block].ops))
        .collect();
    if calls.is_empty() || frame_is_needed(func, egraph) {
        return false;
    }

    let (mut looped, header) = behind_new_entry(func, egraph);
    for block in calls {
        // The new entry block comes first.
        jump_to_header(&mut looped.blocks[block + 1], header);
        trace::fired("tail-loop");
    }
    *func = looped;
    true
}

/// Whether a block ends by calling `func` itself with its own parameter types and
/// returning the result.
fn is_self_tail_call(func: &Function, egraph: &EGraph, ops: &[EffectfulOp]) -> bool {
    let [
        ..,
        EffectfulOp::Call {
            callee: Callee::Symbol(callee),
            arg_tys,
            results,
            variadic: false,
            ..
        },
        EffectfulOp::Ret { vals, .. },
    ] = ops
    else {
        return false;
    };
    *callee == func.name
        && *arg_tys == func.param_types
        // A copy is made for the call, and the jump that replaces it makes none.
        && !arg_tys.iter().any(ArgType::is_copy)
        && returns_call_result(egraph, vals, results)
}

/// Copies `func` with its body behind an entry block that only passes the parameters
/// on, and returns the copy with the id of the block that receives them.
fn behind_new_entry(func: &Function, egraph: &EGraph) -> (Function, BlockId) {
    let param_types: Vec<Type> = func.param_types.iter().map(ArgType::ty).collect();
    let mut looped = Function::new(
        func.name.clone(),
        func.param_types.clone(),
        func.return_types.clone(),
    );
    looped.noinline = func.noinline;
    looped.calls_returning_twice = func.calls_returning_twice;
    looped.linkage = func.linkage;
    looped.conv = func.conv;
    looped.placement = func.placement.clone();
    let entry = looped.fresh_block_id();
    looped.blocks.push(BasicBlock::new(entry, Vec::new()));

    // `RemapContext` numbers the copied blocks from the entry's id on, in order.
    let header = entry + 1;
    let mut graph = EGraph::new();
    let mut header_params: Vec<ClassId> = Vec::new();
    for (index, ty) in (0u32..).zip(&param_types) {
        looped
            .param_class_ids
            .push(graph.add_op(PureOp::Param(index, ty.clone()), &[]));
        header_params.push(graph.add_op(PureOp::BlockParam(header, index, ty.clone()), &[]));
    }

    let mut remap = RemapContext::new(&looped, func, &header_params, None);
    remap.import_egraph(&mut graph, egraph);
    looped.blocks.extend(remap.remap_blocks(func));
    looped.blocks[1].param_types = param_types;
    looped.blocks[0].ops.push(EffectfulOp::Jump {
        target: header,
        args: TermArgs::classes(looped.param_class_ids.iter().copied()),
    });
    looped.stack_slots = func.stack_slots.clone();
    looped.machine_code = func.machine_code.clone();
    looped.source = func.source.clone();
    looped.next_block_id = header + func.blocks.len() as BlockId;
    looped.egraph = Some(graph);
    (looped, header)
}

/// Replaces the call and return a block ends with by a jump passing the arguments.
fn jump_to_header(block: &mut BasicBlock, header: BlockId) {
    block.ops.pop();
    let Some(EffectfulOp::Call { args, .. }) = block.ops.pop() else {
        unreachable!("block {} was found to end in a tail call", block.id);
    };
    block.ops.push(EffectfulOp::Jump {
        target: header,
        args: TermArgs::classes(args.iter().map(EffOperand::class)),
    });
}
