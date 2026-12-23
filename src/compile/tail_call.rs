//! Which calls leave the function by a jump.
//!
//! A call whose result is returned untouched needs nothing of this function once
//! its arguments are in place, so it becomes a `jmp`: to the top of this body when
//! the callee is this function, and to the callee, frame torn down first, when it
//! is another.
//!
//! **The callee must have no way to reach this frame.** After the jump the frame
//! belongs to the callee: another function builds its own over it, and a
//! self-call writes the next invocation's locals into the same slots. A pointer
//! to a local that the callee can read then names someone else's data. The
//! pointer need not be an argument of the tail call: one stored to memory or
//! given to an earlier call is reachable too, so any escape anywhere in the
//! function keeps every call a call.

use std::collections::BTreeSet;

use crate::egraph::egraph::EGraph;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp};
use crate::x86::abi::ArgLoc;
use crate::x86::inst::LabelId;

/// How a tail call reaches its callee.
///
/// The two differ in whether the frame this function built is the one the callee
/// will run in.
#[derive(Debug, Clone, Copy)]
pub(super) enum TailCall {
    /// The callee is this function, so the frame it needs is the one already
    /// standing. Jump to the label bound after the prologue with the arguments in
    /// their ABI registers, which is the state a fresh entry would be in.
    SelfEntry(LabelId),
    /// The callee will build its own frame, so this one comes down first. The
    /// epilogue runs, leaving RSP on the return address the original `call`
    /// pushed, and the jump goes to the symbol, so the callee returns straight
    /// past this function.
    Other,
}

/// For each block, the tail call its last call becomes, if it does.
pub(super) fn tail_calls(func: &Function, egraph: &EGraph) -> Vec<Option<TailCall>> {
    let found: Vec<Option<TailCall>> = func
        .blocks
        .iter()
        .map(|block| in_tail_position(func, egraph, &block.ops))
        .collect();
    if found.iter().any(Option::is_some) && frame_escapes(func, egraph) {
        return vec![None; found.len()];
    }
    found
}

/// The call right before a `Ret` that returns exactly its result, with every
/// argument in a register: a stack argument would have to be written into this
/// function's incoming argument area, which is its caller's memory.
fn in_tail_position(func: &Function, egraph: &EGraph, ops: &[EffectfulOp]) -> Option<TailCall> {
    let [
        ..,
        EffectfulOp::Call {
            func: callee,
            args,
            arg_tys,
            ret_tys,
            results,
            conv,
            variadic: false,
            ..
        },
        EffectfulOp::Ret { val, .. },
    ] = ops
    else {
        return None;
    };
    // Its caller expects this function's registers back, and the callee's shadow space
    // is the one this function's caller left.
    if *conv != func.conv {
        return None;
    }
    let is_self = *callee == func.name;
    // The callee's return has to be this function's return. A `long` returned
    // where an `int` is declared would leave the caller reading a register
    // nobody narrowed.
    if !is_self && ret_tys != &func.return_types {
        return None;
    }
    let in_registers = conv
        .assign_args(arg_tys)
        .iter()
        .all(|loc| matches!(loc, ArgLoc::Reg(_)));
    let returns_result = returns_call_result(egraph, val.as_ref(), results);
    if !in_registers || !returns_result || args.len() != arg_tys.len() {
        return None;
    }
    Some(if is_self {
        TailCall::SelfEntry(func.blocks[0].id as LabelId)
    } else {
        TailCall::Other
    })
}

/// Whether a return hands back exactly what the call before it returned.
pub(super) fn returns_call_result(
    egraph: &EGraph,
    returned: Option<&EffOperand>,
    results: &[EffOperand],
) -> bool {
    match (returned, results.first()) {
        (None, None) => true,
        (Some(v), Some(r)) => egraph.find_immutable(v.class()) == egraph.find_immutable(r.class()),
        _ => false,
    }
}

/// Whether a value computed from the address of a stack slot is stored or passed
/// to a call. Loading and storing *through* one is not an escape.
pub(super) fn frame_escapes(func: &Function, egraph: &EGraph) -> bool {
    if func.stack_slots.is_empty() {
        return false;
    }
    let derived = stack_derived(func, egraph);
    let is_derived = |class: ClassId| derived.contains(&egraph.find_immutable(class));
    func.blocks
        .iter()
        .flat_map(|block| &block.ops)
        .any(|op| match op {
            EffectfulOp::Store { val, .. } => is_derived(val.class()),
            EffectfulOp::Call { args, .. } => args.iter().any(|arg| is_derived(arg.class())),
            // Through its address, never storing it.
            EffectfulOp::Sync { op, args, .. } => {
                let values = args.iter().skip(usize::from(op.has_address()));
                values.map(EffOperand::class).any(is_derived)
            }
            EffectfulOp::Load { .. }
            | EffectfulOp::Branch { .. }
            | EffectfulOp::Jump { .. }
            | EffectfulOp::Ret { .. } => false,
        })
}

/// Every class with a stack address among its operands, however far back,
/// followed through block parameters.
fn stack_derived(func: &Function, egraph: &EGraph) -> BTreeSet<ClassId> {
    let mut derived: BTreeSet<ClassId> = BTreeSet::new();
    loop {
        let before = derived.len();
        for index in 0..egraph.arena_len() {
            let id = ClassId(index as u32);
            if egraph.find_immutable(id) != id || derived.contains(&id) {
                continue;
            }
            let from_stack = egraph.class(id).nodes.iter().any(|node| {
                matches!(node.op, Op::Pseudo(PseudoOp::StackAddr(_)))
                    || node.children.iter().any(|&child| {
                        child != ClassId::NONE && derived.contains(&egraph.find_immutable(child))
                    })
            });
            if from_stack {
                derived.insert(id);
            }
        }
        for (target, args) in func.blocks.iter().flat_map(|b| edges(b.ops.last())) {
            for (index, arg) in args.class_ids().enumerate() {
                if derived.contains(&egraph.find_immutable(arg))
                    && let Some(param) = egraph.block_param_class(target, index as u32)
                {
                    derived.insert(egraph.find_immutable(param));
                }
            }
        }
        if derived.len() == before {
            return derived;
        }
    }
}

/// The blocks a terminator passes arguments to, with those arguments.
fn edges(terminator: Option<&EffectfulOp>) -> Vec<(BlockId, &TermArgs)> {
    match terminator {
        Some(EffectfulOp::Jump { target, args }) => vec![(*target, args)],
        Some(EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        }) => vec![(*bb_true, true_args), (*bb_false, false_args)],
        _ => Vec::new(),
    }
}
