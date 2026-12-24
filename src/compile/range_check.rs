//! Two branches that hold a value between two constants become one unsigned compare.
//!
//! ```text
//! A: branch x >= 48 -> B, out          A: jump B
//! B: branch x <= 57 -> in, out    =>   B: branch x - 48 <=u 9 -> in, out
//! ```
//!
//! Subtracting the lower end sends everything below it past the upper one, since the
//! subtraction wraps. It holds for a signed range and for an unsigned one, wherever both
//! ends are read the same way. The loop that parses a number reads `x - 48` itself, and
//! then the compare costs no subtraction of its own.
//!
//! `B` may do nothing but test, and both failures must leave for the same block with the
//! same values. `A` is left with a jump, so `B` keeps its predecessor and
//! [`super::block_join`] makes one block of the two.
//!
//! Runs after the loop passes, which know a counter by the test against its bound.

use std::collections::BTreeMap;

use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use super::cfg::predecessor_indices;
use super::ranges::Range;

/// Joins every such pair of branches. Returns whether any changed.
pub(super) fn run_range_checks(func: &mut Function, egraph: &mut EGraph) -> bool {
    let preds = predecessor_indices(func);
    let index: BTreeMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(at, block)| (block.id, at))
        .collect();
    let mut changed = false;
    for first in 0..func.blocks.len() {
        for into_second in [true, false] {
            let Some(entered) = edge(func, first, into_second) else {
                continue;
            };
            let second = index[&entered.target];
            if second == first || preds[second].len() != 1 || func.blocks[second].ops.len() != 1 {
                continue;
            }
            let Some((flags, cc)) = one_test(func, egraph, first, into_second, second) else {
                continue;
            };
            let jump = EffectfulOp::Jump {
                target: entered.target,
                args: entered.args.clone(),
            };
            *func.blocks[first].ops.last_mut().expect("it branches") = jump;
            let Some(EffectfulOp::Branch {
                cond, cc: tested, ..
            }) = func.blocks[second].ops.last_mut()
            else {
                unreachable!("the second test is a branch");
            };
            *cond = EffOperand::Class(flags);
            *tested = cc;
            changed = true;
            break;
        }
    }
    changed
}

/// One way out of a branch.
struct Edge<'a> {
    target: BlockId,
    args: &'a TermArgs,
}

/// The way `block` leaves when its condition is `holds`.
fn edge(func: &Function, block: usize, holds: bool) -> Option<Edge<'_>> {
    match func.blocks[block].ops.last()? {
        EffectfulOp::Branch {
            bb_true,
            true_args: args,
            ..
        } if holds => Some(Edge {
            target: *bb_true,
            args,
        }),
        EffectfulOp::Branch {
            bb_false,
            false_args: args,
            ..
        } => Some(Edge {
            target: *bb_false,
            args,
        }),
        _ => None,
    }
}

/// The flags and condition under which `second` leaves by its true edge once it answers for
/// `first` too, whose condition is `into_second` where it goes there.
fn one_test(
    func: &Function,
    egraph: &mut EGraph,
    first: usize,
    into_second: bool,
    second: usize,
) -> Option<(ClassId, CondCode)> {
    let out = edge(func, first, !into_second)?;
    let is_out = |e: &Edge| {
        let canon = |c| egraph.unionfind.find_immutable(c);
        e.target == out.target
            && e.args
                .class_ids()
                .map(canon)
                .eq(out.args.class_ids().map(canon))
    };
    let stays = [true, false].map(|holds| edge(func, second, holds).is_some_and(|e| !is_out(&e)));
    let inside = match stays {
        [true, false] => true,
        [false, true] => false,
        _ => return None,
    };

    let (x, one) = bound(func, egraph, first, into_second)?;
    let (y, other) = bound(func, egraph, second, inside)?;
    if x != y || one.signed != other.signed {
        return None;
    }
    let (low, high) = match (one.end, other.end) {
        (End::Low(low), End::High(high)) | (End::High(high), End::Low(low)) => (low, high),
        _ => return None,
    };
    if low >= high {
        return None;
    }
    let ty = egraph.class(x).ty.clone();
    let offset = if low == 0 {
        x
    } else {
        let low = constant(egraph, low, &ty);
        egraph.add_op(PureOp::Sub, &[x, low])
    };
    let width = constant(egraph, high - low, &ty);
    let flags = egraph.add_op(PureOp::Icmp(CondCode::Ule), &[offset, width]);
    let cc = if inside { CondCode::Ule } else { CondCode::Ugt };
    Some((flags, cc))
}

/// An end of a range, which belongs to it.
enum End {
    Low(i128),
    High(i128),
}

pub(super) struct Bound {
    end: End,
    signed: bool,
}

impl Bound {
    /// The values of type `ty` inside it, read as signed, or `None` where they are not one range.
    pub(super) fn range(&self, ty: &Type) -> Option<Range> {
        let whole = Range::whole(ty);
        let negative = 1i128 << ty.bit_width();
        match self.end {
            End::Low(low) if self.signed => Some(Range { low, ..whole }),
            End::High(high) if self.signed => Some(Range { high, ..whole }),
            End::High(high) if high <= whole.high => Some(Range { low: 0, high }),
            End::Low(low) if low > whole.high => Some(Range {
                low: low - negative,
                high: -1,
            }),
            _ => None,
        }
    }
}

/// The value `block` branches on and the bound it has where the condition is `holds`.
pub(super) fn bound(
    func: &Function,
    egraph: &EGraph,
    block: usize,
    holds: bool,
) -> Option<(ClassId, Bound)> {
    let Some(EffectfulOp::Branch { cond, cc, .. }) = func.blocks[block].ops.last() else {
        return None;
    };
    let cc = if holds { *cc } else { cc.negated() };
    let flags = egraph.unionfind.find_immutable(cond.class());
    let node = egraph
        .class(flags)
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::Pure(PureOp::Icmp(_))))?;
    let (lhs, rhs) = (node.children[0], node.children[1]);
    let (x, (k, ty), cc) = match (egraph.get_constant(lhs), egraph.get_constant(rhs)) {
        (None, Some(k)) => (lhs, k, cc),
        (Some(k), None) => (rhs, k, cc.swapped()?),
        _ => return None,
    };
    if !matches!(ty, Type::I32 | Type::I64) {
        return None;
    }
    let signed = matches!(
        cc,
        CondCode::Slt | CondCode::Sle | CondCode::Sgt | CondCode::Sge
    );
    let k = match (&ty, signed) {
        (Type::I32, true) => i128::from(k as i32),
        (Type::I32, false) => i128::from(k as u32),
        (_, true) => i128::from(k),
        (_, false) => i128::from(k as u64),
    };
    let end = match cc {
        CondCode::Sge | CondCode::Uge => End::Low(k),
        CondCode::Sgt | CondCode::Ugt => End::Low(k + 1),
        CondCode::Sle | CondCode::Ule => End::High(k),
        CondCode::Slt | CondCode::Ult => End::High(k - 1),
        _ => return None,
    };
    let x = egraph.unionfind.find_immutable(x);
    Some((x, Bound { end, signed }))
}

/// `k` as a constant of type `ty`, which wraps it.
fn constant(egraph: &mut EGraph, k: i128, ty: &Type) -> ClassId {
    let k = match ty {
        Type::I32 => i64::from(k as i32),
        _ => k as i64,
    };
    egraph.add_op(PureOp::Iconst(k, ty.clone()), &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;

    /// `first(p0, a) && second(p0, b)`, each written with the constant on the side `swap`
    /// asks for, and whether the pass made one test of it.
    fn joined(first: (CondCode, i64), second: (CondCode, i64), ty: Type, swap: bool) -> bool {
        let one = [ty.clone()];
        let mut b = FunctionBuilder::new("r", &one, &one);
        let x = b.params()[0];
        let [test, inside, out] = [(); 3].map(|()| b.create_block());
        for ((cc, k), at, next) in [(first, None, test), (second, Some(test), inside)] {
            if let Some(at) = at {
                b.set_block(at);
            }
            let k = b.iconst(k, ty.clone());
            let flags = if swap {
                b.icmp(cc.swapped().expect("an ordering"), k, x)
            } else {
                b.icmp(cc, x, k)
            };
            b.branch(flags, next, out, &[], &[]);
        }
        for (block, k) in [(inside, 1), (out, 0)] {
            b.set_block(block);
            let k = b.iconst(k, ty.clone());
            b.ret(Some(k));
        }
        let mut func = b.finalize().expect("a range check");
        let mut egraph = func.egraph.take().expect("builder attaches an e-graph");
        let changed = run_range_checks(&mut func, &mut egraph);
        assert_eq!(
            matches!(func.blocks[0].ops.last(), Some(EffectfulOp::Jump { .. })),
            changed
        );
        changed
    }

    #[test]
    fn both_ends_read_the_same_way_are_one_test() {
        use CondCode::*;
        for ty in [Type::I32, Type::I64] {
            for swap in [false, true] {
                assert!(joined((Sge, 48), (Sle, 57), ty.clone(), swap));
                assert!(joined((Slt, 58), (Sgt, 47), ty.clone(), swap));
                assert!(joined((Uge, 5), (Ult, 90), ty.clone(), swap));
                assert!(joined((Sge, -9), (Sle, 9), ty.clone(), swap));
            }
        }
    }

    #[test]
    fn no_range_is_no_test() {
        use CondCode::*;
        for (first, second) in [
            ((Sge, 48), (Ule, 57)),
            ((Sge, 48), (Sge, 57)),
            ((Sge, 57), (Sle, 48)),
            ((Ne, 48), (Sle, 57)),
        ] {
            assert!(
                !joined(first, second, Type::I32, false),
                "{first:?} {second:?}"
            );
        }
    }
}
