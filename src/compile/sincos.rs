//! The calls `sin(x)` and `cos(x)` of one `x` become one call of `sincos`.
//!
//! Both functions first reduce the angle, which is a good part of their work and the same for the
//! two. `sincos` does it once. It is not in the C standard: glibc and musl have it next to the
//! other two, and gcc calls it on Linux under the same conditions.
//!
//! The two calls have to be in one block. Nothing between them matters, since neither reads nor
//! writes memory that a program can name but `errno`, which `sincos` sets as they do.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::EGraph;
use crate::ir::call_conv::{ArgType, CallConv};
use crate::ir::effectful::{Callee, EffOperand, EffectfulOp};
use crate::ir::function::{Function, StackSlotData};
use crate::ir::op::{ClassId, PseudoOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

use super::canon::canonicalize_class_refs;

/// The widest result, and so the distance between the two in the frame.
const RESULT_BYTES: u32 = 8;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Half {
    Sin,
    Cos,
}

/// A call of one of the functions.
struct HalfCall {
    index: usize,
    half: Half,
    angle: ClassId,
    ty: Type,
    result: ClassId,
    line: Line,
}

/// Joins the calls in all of `functions`. A function of one of the names that the module defines
/// is not the C library's, and its calls stay.
pub(super) fn join_sin_and_cos(functions: &mut [Function]) {
    let defined: BTreeSet<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    let free = |names: [&str; 3]| names.iter().all(|name| !defined.contains(name));
    let double = free(["sin", "cos", "sincos"]);
    let single = free(["sinf", "cosf", "sincosf"]);
    for func in functions.iter_mut() {
        let Some(mut egraph) = func.egraph.take() else {
            continue;
        };
        let pairs: Vec<(usize, HalfCall, HalfCall)> = (func.blocks.iter().enumerate())
            .flat_map(|(block, b)| {
                let pairs = pairs_in(&b.ops, &egraph);
                pairs.into_iter().map(move |(a, b)| (block, a, b))
            })
            .filter(|(_, first, _)| {
                if first.ty == Type::F64 {
                    double
                } else {
                    single
                }
            })
            .collect();
        if !pairs.is_empty() {
            crate::trace::fired("sincos");
            // The results are read right behind each call, so all calls can use one place.
            let slot = func.stack_slots.len() as u32;
            func.stack_slots.push(StackSlotData {
                size: 2 * RESULT_BYTES,
                align: RESULT_BYTES,
            });
            // From the last, which leaves the indices in front of it as they are.
            for (block, first, second) in pairs.into_iter().rev() {
                join(
                    &mut func.blocks[block].ops,
                    &first,
                    &second,
                    slot,
                    &mut egraph,
                );
            }
            egraph.rebuild();
            canonicalize_class_refs(func, &egraph);
        }
        func.egraph = Some(egraph);
    }
}

/// The pairs of calls in `ops` that can be joined, by the index of the first of each. No two
/// pairs overlap.
fn pairs_in(ops: &[EffectfulOp], egraph: &EGraph) -> Vec<(HalfCall, HalfCall)> {
    let mut open: BTreeMap<ClassId, HalfCall> = BTreeMap::new();
    let mut pairs: Vec<(HalfCall, HalfCall)> = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        let Some(call) = half_call(index, op, egraph) else {
            continue;
        };
        match open.remove(&call.angle) {
            Some(first) if first.half != call.half && first.ty == call.ty => {
                let behind_last = pairs
                    .last()
                    .is_none_or(|(_, last)| last.index < first.index);
                if behind_last {
                    pairs.push((first, call));
                }
            }
            _ => {
                open.insert(call.angle, call);
            }
        }
    }
    pairs
}

fn half_call(index: usize, op: &EffectfulOp, egraph: &EGraph) -> Option<HalfCall> {
    let EffectfulOp::Call {
        callee: Callee::Symbol(name),
        args,
        arg_tys,
        ret_tys,
        results,
        conv: CallConv::SysV,
        variadic: false,
        must_tail: false,
        line,
    } = op
    else {
        return None;
    };
    let (half, ty) = match name.as_str() {
        "sin" => (Half::Sin, Type::F64),
        "cos" => (Half::Cos, Type::F64),
        "sinf" => (Half::Sin, Type::F32),
        "cosf" => (Half::Cos, Type::F32),
        _ => return None,
    };
    let ([angle], [result]) = (args.as_slice(), results.as_slice()) else {
        return None;
    };
    let typed = *arg_tys == [ArgType::Value(ty.clone())] && *ret_tys == [ty.clone()];
    typed.then(|| HalfCall {
        index,
        half,
        angle: egraph.find_immutable(angle.class()),
        ty,
        result: result.class(),
        line: *line,
    })
}

/// Puts the one call in the place of `first`, with its results read from `slot`, and takes
/// `second` away.
fn join(
    ops: &mut Vec<EffectfulOp>,
    first: &HalfCall,
    second: &HalfCall,
    slot: u32,
    egraph: &mut EGraph,
) {
    let line = first.line;
    egraph.line = line;
    let sin_at = egraph.add_op(PseudoOp::StackAddr(slot), &[]);
    let cos_at = super::memory_calls::offset_from(egraph, sin_at, i64::from(RESULT_BYTES));
    let place = |half| match half {
        Half::Sin => EffOperand::Class(sin_at),
        Half::Cos => cos_at,
    };
    let name = if first.ty == Type::F64 {
        "sincos"
    } else {
        "sincosf"
    };
    let pointer = ArgType::Value(Type::I64);
    let mut steps = vec![EffectfulOp::Call {
        callee: Callee::Symbol(name.into()),
        args: vec![
            EffOperand::Class(first.angle),
            place(Half::Sin),
            place(Half::Cos),
        ],
        arg_tys: vec![ArgType::Value(first.ty.clone()), pointer.clone(), pointer],
        ret_tys: Vec::new(),
        results: Vec::new(),
        conv: CallConv::SysV,
        variadic: false,
        must_tail: false,
        line,
    }];
    for call in [first, second] {
        let uid = egraph.fresh_effect_uid();
        let loaded = egraph.add_op(PseudoOp::LoadResult(uid, call.ty.clone()), &[]);
        steps.push(EffectfulOp::Load {
            addr: place(call.half),
            ty: call.ty.clone(),
            result: EffOperand::Class(loaded),
            within: None,
            line,
        });
        super::memory_calls::replace_call_result(egraph, call.result, loaded);
    }
    ops.remove(second.index);
    ops.splice(first.index..=first.index, steps);
}
