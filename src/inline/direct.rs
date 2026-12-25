//! Calls of a value that is known to be a function's address become calls of that function,
//! which the inliner can then look into.

use std::collections::BTreeMap;

use crate::egraph::egraph::EGraph;
use crate::ir::effectful::{Callee, EffOperand, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{Op, PseudoOp};

/// Names the callee of every call in `functions[caller]` whose address is known, and returns
/// those names. `defined` has the functions by name.
///
/// A call that does not pass what the function takes, or not as it takes it, stays as it is.
pub(super) fn name_callees(
    functions: &mut [Function],
    caller: usize,
    defined: &BTreeMap<String, usize>,
) -> Vec<String> {
    let mut named = Vec::new();
    let mut blocks = std::mem::take(&mut functions[caller].blocks);
    let egraph = functions[caller].egraph.as_ref();
    for op in blocks.iter_mut().flat_map(|block| &mut block.ops) {
        let Some(name) = egraph.and_then(|egraph| known_callee(egraph, op)) else {
            continue;
        };
        if let Some(&index) = defined.get(&name)
            && !agrees(op, &functions[index])
        {
            continue;
        }
        if let EffectfulOp::Call { callee, .. } = op {
            *callee = Callee::Symbol(name.clone());
            named.push(name);
        }
    }
    functions[caller].blocks = blocks;
    named
}

/// The function whose address the call `op` goes to.
fn known_callee(egraph: &EGraph, op: &EffectfulOp) -> Option<String> {
    let EffectfulOp::Call { callee, .. } = op else {
        return None;
    };
    let address = callee.value().map(EffOperand::class)?;
    let nodes = &egraph.class(egraph.find_immutable(address)).nodes;
    nodes.iter().find_map(|node| match &node.op {
        Op::Pseudo(PseudoOp::GlobalAddr(name, _)) => Some(name.clone()),
        _ => None,
    })
}

/// Whether the call `op` is one that `callee` is declared for.
pub(super) fn agrees(op: &EffectfulOp, callee: &Function) -> bool {
    matches!(
        op,
        EffectfulOp::Call { arg_tys, ret_tys, conv, variadic: false, .. }
            if *arg_tys == callee.param_types
                && *ret_tys == callee.return_types
                && *conv == callee.conv
    )
}
