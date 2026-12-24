//! Functions that call each other in tail position become one that calls itself.
//!
//! ```text
//! even(n): if n == 0 return a; return odd(n - 1)
//! odd(n):  if n == 0 return b; return even(n - 1)
//! ```
//!
//! With `odd` inlined, `even` calls only itself, which `tail_loop` turns into a loop. The
//! inliner alone refuses both calls: each function is recursive, and inlining a recursive
//! function has no natural end. Here it has one. Every call that can lead back to `even`
//! is replaced by the body of what it calls until only calls to `even` are left, and where
//! that takes too much code nothing is changed.
//!
//! The other functions of the cycle keep their bodies. They now end in a call to a
//! function that is not recursive, which the inliner treats like any other.

use std::collections::BTreeSet;

use crate::inline::callgraph::{build_call_graph, mutually_recursive};
use crate::inline::transform::inline_tail_call;
use crate::ir::effectful::{Callee, EffectfulOp};
use crate::ir::function::Function;
use crate::trace;

use super::CompileOptions;
use super::tail_call::returns_call_result;
use super::tail_loop::run_tail_loop;

/// Collapses every cycle of tail calls into a loop in its first function that can hold it.
/// Returns whether there was one.
pub(super) fn run_tail_cycle(functions: &mut [Function], opts: &CompileOptions) -> bool {
    let mut cycles = mutually_recursive(&build_call_graph(functions));
    let mut changed = false;
    for i in 0..functions.len() {
        let name = &functions[i].name;
        let Some(cycle) = cycles.iter().find(|cycle| cycle.contains(name)) else {
            continue;
        };
        let Some(looped) = collapse(functions, i, cycle, opts) else {
            continue;
        };
        functions[i] = looped;
        cycles = mutually_recursive(&build_call_graph(functions));
        trace::fired("tail-cycle");
        changed = true;
    }
    changed
}

/// Function `at` with every call to another of its `cycle` inlined and its calls to itself
/// made a loop, or `None` where one of them is not a tail call or the code grows too much.
fn collapse(
    functions: &[Function],
    at: usize,
    cycle: &BTreeSet<String>,
    opts: &CompileOptions,
) -> Option<Function> {
    let mut func = functions[at].clone();
    // What the inliner allows a function with one caller to bring.
    let mut budget = opts.max_inline_nodes * 4;
    while let Some((block, callee)) = next_call(&func, cycle) {
        let callee = functions.iter().find(|f| f.name == callee)?;
        // At least one, so that functions that only call each other run out too.
        let nodes = callee.egraph.as_ref()?.node_count().max(1);
        budget = budget.checked_sub(nodes)?;
        if callee.noinline || callee.calls_returning_twice || !is_tail_call(&func, block, callee) {
            return None;
        }
        inline_tail_call(&mut func, block, callee);
    }
    run_tail_loop(&mut func).then_some(func)
}

/// The block of a call to another of `cycle`, and whom it calls.
fn next_call(func: &Function, cycle: &BTreeSet<String>) -> Option<(usize, String)> {
    let blocks = func.blocks.iter().enumerate();
    blocks
        .flat_map(|(b, block)| block.ops.iter().map(move |op| (b, op)))
        .find_map(|(b, op)| match op {
            EffectfulOp::Call { callee, .. } => {
                let is_other = |name: &&String| **name != func.name && cycle.contains(*name);
                let name = callee.symbol().filter(is_other)?;
                Some((b, name.clone()))
            }
            _ => None,
        })
}

/// Whether `block` ends by calling `callee` as it is declared and returning its result
/// as `func`'s own.
fn is_tail_call(func: &Function, block: usize, callee: &Function) -> bool {
    let [
        ..,
        EffectfulOp::Call {
            callee: Callee::Symbol(name),
            arg_tys,
            ret_tys,
            results,
            conv,
            variadic: false,
            ..
        },
        EffectfulOp::Ret { vals, .. },
    ] = func.blocks[block].ops.as_slice()
    else {
        return false;
    };
    *name == callee.name
        && *conv == callee.conv
        && *arg_tys == callee.param_types
        && *ret_tys == callee.return_types
        && callee.return_types == func.return_types
        && func
            .egraph
            .as_ref()
            .is_some_and(|egraph| returns_call_result(egraph, vals, results))
}
