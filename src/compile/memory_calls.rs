//! Calls of the C library's `memcpy`, `memmove` and `memset` for a few bytes become loads and
//! stores, and `strlen` of a constant string becomes its length. `abs`, `labs`, `llabs`, `fabs` and
//! `fabsf` become the instruction or three that they are.
//!
//! C reads a word from any address with `memcpy(&word, p, 4)`. As a call that costs every
//! register a callee may write, and it keeps `word` in memory. As a load and a store, the
//! passes after this one see through both.
//!
//! This runs before inlining, whose costs then are those of what is really done, and again
//! after it, for the sizes that are constants only in the caller.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::EGraph;
use crate::emit::object::GlobalInfo;
use crate::ir::call_conv::{ArgType, CallConv};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{Callee, EffOperand, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

use super::canon::canonicalize_class_refs;

/// The most bytes that are copied or set without a call: four registers of 16 bytes.
const MOST_BYTES: i64 = 64;

/// What the calls of a module can be known to do.
struct Library<'a> {
    /// The functions among those handled here that the module does not define. One that it
    /// defines is not the C library's, and stays a call.
    functions: Vec<&'static str>,
    /// The module's constant data that holds no address, by name.
    constants: BTreeMap<&'a str, &'a [u8]>,
}

/// Expands the calls in all of `functions`. `rodata` is the module's constant data.
pub(super) fn expand_memory_calls(functions: &mut [Function], rodata: &[GlobalInfo]) {
    let defined: BTreeSet<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    let names = [
        "memcpy", "memmove", "memset", "strlen", "abs", "labs", "llabs", "fabs", "fabsf",
    ];
    let constants = rodata.iter().filter(|data| data.addresses.is_empty());
    let library = Library {
        functions: names.into_iter().filter(|n| !defined.contains(n)).collect(),
        constants: constants
            .filter_map(|data| Some((data.name.as_str(), data.init.as_deref()?)))
            .collect(),
    };
    for func in functions.iter_mut() {
        let Some(mut egraph) = func.egraph.take() else {
            continue;
        };
        for block in &mut func.blocks {
            let mut index = 0;
            while index < block.ops.len() {
                let Some(steps) = library.expand(&block.ops[index], &mut egraph) else {
                    index += 1;
                    continue;
                };
                crate::trace::fired("memory-calls");
                let count = steps.len();
                block.ops.splice(index..=index, steps);
                index += count;
            }
        }
        canonicalize_class_refs(func, &egraph);
        func.egraph = Some(egraph);
    }
}

impl Library<'_> {
    /// What does the same as the call `op`, if it is of one of the functions and what it does
    /// is known and small.
    fn expand(&self, op: &EffectfulOp, egraph: &mut EGraph) -> Option<Vec<EffectfulOp>> {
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
        if !self.functions.contains(&name.as_str()) || ret_tys.len() > 1 {
            return None;
        }
        egraph.line = *line;
        let args: Vec<ClassId> = args.iter().map(EffOperand::class).collect();
        let takes = |types: &[Type]| {
            let types = types.iter().cloned().map(ArgType::Value);
            arg_tys.iter().cloned().eq(types)
        };
        let returns = |ty: Type| ret_tys.is_empty() || *ret_tys == [ty];
        let (steps, returned) = match (name.as_str(), args.as_slice()) {
            ("strlen", &[of]) if takes(&[Type::I64]) && returns(Type::I64) => {
                let length = self.length_at(egraph, of)?;
                let length = egraph.add_op(PureOp::Iconst(length, Type::I64), &[]);
                (Vec::new(), length)
            }
            ("memset", &[to, value, size])
                if takes(&[Type::I64, Type::I32, Type::I64]) && returns(Type::I64) =>
            {
                let size = few_bytes(egraph, size)?;
                let (value, _) = egraph.get_constant(value)?;
                (set(egraph, to, value as u8, size, *line), to)
            }
            ("memcpy" | "memmove", &[to, from, size])
                if takes(&[Type::I64, Type::I64, Type::I64]) && returns(Type::I64) =>
            {
                let size = few_bytes(egraph, size)?;
                (copy(egraph, to, from, size, *line), to)
            }
            ("abs", &[of]) if takes(&[Type::I32]) && returns(Type::I32) => {
                (Vec::new(), distance_from_zero(egraph, of, &Type::I32))
            }
            ("labs" | "llabs", &[of]) if takes(&[Type::I64]) && returns(Type::I64) => {
                (Vec::new(), distance_from_zero(egraph, of, &Type::I64))
            }
            ("fabs", &[of]) if takes(&[Type::F64]) && returns(Type::F64) => {
                let bits = (Type::I64, i64::MAX);
                (Vec::new(), without_sign(egraph, of, Type::F64, bits))
            }
            ("fabsf", &[of]) if takes(&[Type::F32]) && returns(Type::F32) => {
                let bits = (Type::I32, i64::from(i32::MAX));
                (Vec::new(), without_sign(egraph, of, Type::F32, bits))
            }
            _ => return None,
        };
        if let [result] = results.as_slice() {
            replace_call_result(egraph, result.class(), returned);
            egraph.rebuild();
        }
        Some(steps)
    }

    /// The length of the string at `address`, if it lies in constant data.
    fn length_at(&self, egraph: &EGraph, address: ClassId) -> Option<i64> {
        let nodes = |class| &egraph.class(class).nodes;
        let symbol_of = |class| {
            nodes(class).iter().find_map(|node| match &node.op {
                Op::Pseudo(PseudoOp::GlobalAddr(name, _)) => Some(name.as_str()),
                _ => None,
            })
        };
        let (name, offset) = symbol_of(address).map(|name| (name, 0)).or_else(|| {
            nodes(address).iter().find_map(|node| {
                let (Op::Pure(PureOp::Add), &[a, b]) = (&node.op, node.children.as_slice()) else {
                    return None;
                };
                let at = |base, offset| Some((symbol_of(base)?, egraph.get_constant(offset)?.0));
                at(a, b).or_else(|| at(b, a))
            })
        })?;
        let bytes = self.constants.get(name)?;
        let rest = bytes.get(usize::try_from(offset).ok()?..)?;
        rest.iter().position(|&byte| byte == 0).map(|n| n as i64)
    }
}

/// Makes `value` what the class `result` of a call that is taken away stands for.
pub(super) fn replace_call_result(egraph: &mut EGraph, result: ClassId, value: ClassId) {
    let class = egraph.class(result);
    let mut ops = class.nodes.iter().map(|node| &node.op);
    let placeholder = ops.find(|op| op.is_call_result()).cloned();
    let placeholder = placeholder.expect("the class of a call's result holds its placeholder");
    egraph.merge(result, value);
    egraph.remove_result_placeholder(&placeholder);
}

/// The absolute value of an integer. The least one stays as it is, which C leaves undefined.
fn distance_from_zero(egraph: &mut EGraph, value: ClassId, ty: &Type) -> ClassId {
    let zero = egraph.add_op(PureOp::Iconst(0, ty.clone()), &[]);
    let negated = egraph.add_op(PureOp::Sub, &[zero, value]);
    let is_negative = egraph.add_op(PureOp::Icmp(CondCode::Slt), &[value, zero]);
    egraph.add_op(
        PureOp::Select(CondCode::Slt),
        &[is_negative, negated, value],
    )
}

/// A float with its sign bit cleared. `bits` is the integer type as wide and the other bits.
fn without_sign(egraph: &mut EGraph, value: ClassId, ty: Type, bits: (Type, i64)) -> ClassId {
    let (integer, rest) = bits;
    let rest = egraph.add_op(PureOp::Iconst(rest, integer.clone()), &[]);
    let value = egraph.add_op(PureOp::Bitcast(integer), &[value]);
    let cleared = egraph.add_op(PureOp::And, &[value, rest]);
    egraph.add_op(PureOp::Bitcast(ty), &[cleared])
}

/// The number of bytes that `size` is, if it is known and small.
fn few_bytes(egraph: &EGraph, size: ClassId) -> Option<i64> {
    let (size, _) = egraph.get_constant(size)?;
    (0..=MOST_BYTES).contains(&size).then_some(size)
}

/// The stores that set `size` bytes at `to`.
fn set(egraph: &mut EGraph, to: ClassId, byte: u8, size: i64, line: Line) -> Vec<EffectfulOp> {
    let repeated = i64::from_ne_bytes([byte; 8]);
    // A vector of constants would have to be loaded or put together.
    let stores = pieces(size, 8).into_iter().map(|(offset, ty)| {
        let value = match ty {
            Type::I8 => i64::from(repeated as i8),
            Type::I16 => i64::from(repeated as i16),
            Type::I32 => i64::from(repeated as i32),
            _ => repeated,
        };
        let value = egraph.add_op(PureOp::Iconst(value, ty.clone()), &[]);
        EffectfulOp::Store {
            addr: offset_from(egraph, to, offset),
            val: EffOperand::Class(value),
            ty,
            line,
        }
    });
    stores.collect()
}

/// The loads and stores that copy `size` bytes. All are read before any is written, so that
/// `memmove` may be given two places that overlap.
fn copy(
    egraph: &mut EGraph,
    to: ClassId,
    from: ClassId,
    size: i64,
    line: Line,
) -> Vec<EffectfulOp> {
    let mut stores = Vec::new();
    let mut steps = Vec::new();
    let first = egraph.fresh_effect_uid();
    for (uid, (offset, ty)) in (first..).zip(pieces(size, 16)) {
        let loaded = egraph.add_op(PseudoOp::LoadResult(uid, ty.clone()), &[]);
        steps.push(EffectfulOp::Load {
            addr: offset_from(egraph, from, offset),
            ty: ty.clone(),
            result: EffOperand::Class(loaded),
            within: None,
            line,
        });
        stores.push(EffectfulOp::Store {
            addr: offset_from(egraph, to, offset),
            val: EffOperand::Class(loaded),
            ty,
            line,
        });
    }
    steps.extend(stores);
    steps
}

/// Covers `size` bytes with as few accesses of at most `widest` bytes as there can be, by
/// offset and type. The last two can overlap.
fn pieces(size: i64, widest: i64) -> Vec<(i64, Type)> {
    let mut pieces = Vec::new();
    let mut done = 0;
    while done < size {
        let left = size - done;
        // The narrowest that takes all the rest, reaching back over what is done, or else the
        // widest that fits.
        let width = (left as u64).next_power_of_two().min(widest as u64) as i64;
        let width = if width > size { width / 2 } else { width };
        let offset = done.min(size - width);
        let ty = match width {
            1 => Type::I8,
            2 => Type::I16,
            4 => Type::I32,
            8 => Type::I64,
            _ => Type::V128,
        };
        pieces.push((offset, ty));
        done = offset + width;
    }
    pieces
}

pub(super) fn offset_from(egraph: &mut EGraph, base: ClassId, offset: i64) -> EffOperand {
    if offset == 0 {
        return EffOperand::Class(base);
    }
    let offset = egraph.add_op(PureOp::Iconst(offset, Type::I64), &[]);
    EffOperand::Class(egraph.add_op(PureOp::Add, &[base, offset]))
}

#[cfg(test)]
mod tests {
    use super::pieces;

    #[test]
    fn pieces_cover_every_byte_and_no_other() {
        for widest in [8, 16] {
            for size in 0..=64 {
                let mut covered = vec![false; size];
                for (offset, ty) in pieces(size as i64, widest) {
                    let width = ty.byte_size().expect("an access has a size");
                    assert!(width <= widest as usize);
                    covered[offset as usize..][..width].fill(true);
                }
                assert!(covered.iter().all(|&c| c), "{size} bytes by {widest}");
            }
        }
        assert_eq!(pieces(7, 16).len(), 2);
        assert_eq!(pieces(31, 16).len(), 2);
    }
}
