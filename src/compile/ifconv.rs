//! If-conversion: a branch whose arms only choose the value a join receives
//! becomes a jump that passes a `Select`.
//!
//! ```text
//! A: branch cc cond -> T, F        A: jump J(select(cc, cond, t, f))
//! T: jump J(t)               =>
//! F: jump J(f)
//! ```
//!
//! # What this pass decides and what it leaves
//!
//! It decides only that the choice is data rather than control. Which machine
//! form the `Select` takes -- a `cmov`, or branch-free arithmetic when both arms
//! are constants -- is the e-graph's to choose by extraction cost, like every
//! other pure value. So the pass runs before the rewrite, where the `Select` is
//! rewritten like everything else.
//!
//! # Why
//!
//! A branch that only picks a value costs a conditional jump, an unconditional
//! jump out of one arm, and a branch target, and when the condition is data
//! dependent it mispredicts. In a loop it also adds to the branches one 64-byte
//! line holds, which is what pushes a loop out of the op cache
//! (`emit::align::OC_BRANCHES_PER_LINE`): `live/state_machine.c`'s inner `if`s
//! are this shape and put ten branches in one line.
//!
//! # Which branches
//!
//! Each side of the branch is either an arm block that does nothing but jump to
//! the join, or the join itself (a triangle). An arm qualifies when:
//!
//! - its only predecessor is the branching block, so deleting it strands no
//!   other path;
//! - it has no parameters, since its jump could name them and they go with it;
//! - every argument it passes is free to compute in the branching block: a
//!   constant, a parameter, or the result of a load or call that has already
//!   run. Each is a value that exists before the branch, so making it
//!   unconditional computes nothing, and none can trap -- a division in an arm
//!   would divide on a path the program never took.
//!
//! The arguments must be integers; a float `Select` needs a parity-aware
//! `cmov` that isel does not have.
//!
//! Nested `if`s convert innermost first and stop there: an outer arm passes
//! the inner `Select`, which is a computation rather than a value that exists,
//! and it sits behind the inner join, which is a block of its own.

use std::collections::{BTreeMap, BTreeSet};

use smallvec::smallvec;

use crate::egraph::EGraph;
use crate::egraph::enode::ENode;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;

use super::cfg::{block_id_to_idx, predecessor_indices};

/// Convert every qualifying branch. Returns whether anything changed.
pub(super) fn run_ifconv(func: &mut Function, egraph: &mut EGraph) -> bool {
    let id_to_idx = block_id_to_idx(func);
    let preds = predecessor_indices(func);

    // Arms belong to exactly one branching block (their only predecessor), and
    // a branching block is never an arm (an arm holds nothing but a jump), so
    // the conversions found here never overlap and can all be applied.
    let mut conversions: Vec<(usize, Conversion)> = Vec::new();
    for (a, block) in func.blocks.iter().enumerate() {
        if let Some(c) = find_conversion(func, egraph, &id_to_idx, &preds, a, block.ops.last()) {
            conversions.push((a, c));
        }
    }
    if conversions.is_empty() {
        return false;
    }

    let mut dead: BTreeSet<BlockId> = BTreeSet::new();
    for (a, c) in conversions {
        let args: Vec<ClassId> = c
            .true_args
            .iter()
            .zip(&c.false_args)
            .map(|(&t, &f)| {
                if egraph.unionfind.find_immutable(t) == egraph.unionfind.find_immutable(f) {
                    t
                } else {
                    egraph.add(ENode {
                        op: Op::Pure(PureOp::Select(c.cc)),
                        children: smallvec![c.flags, t, f],
                    })
                }
            })
            .collect();
        *func.blocks[a].ops.last_mut().expect("a branch") = EffectfulOp::Jump {
            target: c.join,
            args: TermArgs::classes(args),
        };
        dead.extend(c.arms);
    }
    func.blocks.retain(|b| !dead.contains(&b.id));
    true
}

/// One branch to convert: the join both sides reach, what each side passes it,
/// and the arm blocks that go.
struct Conversion {
    cc: CondCode,
    flags: ClassId,
    join: BlockId,
    true_args: Vec<ClassId>,
    false_args: Vec<ClassId>,
    arms: Vec<BlockId>,
}

/// Where one side of a branch goes, seen through an arm that only forwards.
struct Side {
    join: BlockId,
    args: Vec<ClassId>,
    arm: Option<BlockId>,
}

fn find_conversion(
    func: &Function,
    egraph: &mut EGraph,
    id_to_idx: &BTreeMap<BlockId, usize>,
    preds: &[Vec<usize>],
    a: usize,
    terminator: Option<&EffectfulOp>,
) -> Option<Conversion> {
    let Some(EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        true_args,
        false_args,
    }) = terminator
    else {
        return None;
    };
    if !is_integer_cc(*cc) {
        return None;
    }
    let side = |target: BlockId, args: &TermArgs| -> Side {
        let t = id_to_idx[&target];
        let block = &func.blocks[t];
        match block.ops.as_slice() {
            [
                EffectfulOp::Jump {
                    target: join,
                    args: arm_args,
                },
            ] if preds[t] == [a] && block.param_types.is_empty() => Side {
                join: *join,
                args: arm_args.class_ids().collect(),
                arm: Some(target),
            },
            _ => Side {
                join: target,
                args: args.class_ids().collect(),
                arm: None,
            },
        }
    };
    let t = side(*bb_true, true_args);
    let f = side(*bb_false, false_args);
    // A side that is the join itself takes no arm; with neither side an arm
    // there is nothing to remove, and the branch is a conditional on edges.
    if t.join != f.join || t.join == func.blocks[a].id || (t.arm.is_none() && f.arm.is_none()) {
        return None;
    }
    let speculated =
        |s: &Side| s.arm.is_none() || s.args.iter().all(|&c| exists_already(egraph, c));
    if !speculated(&t) || !speculated(&f) {
        return None;
    }
    if t.args
        .iter()
        .chain(&f.args)
        .any(|&c| !class_type(egraph, c).is_integer())
    {
        return None;
    }
    let flags = flags_of(egraph, cond.class());
    Some(Conversion {
        cc: *cc,
        flags,
        join: t.join,
        true_args: t.args,
        false_args: f.args,
        arms: t.arm.into_iter().chain(f.arm).collect(),
    })
}

/// A value that exists before the branch runs: making it unconditional
/// computes nothing and cannot trap.
fn exists_already(egraph: &EGraph, class: ClassId) -> bool {
    let canon = egraph.unionfind.find_immutable(class);
    egraph.class(canon).nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::Pure(PureOp::Iconst(..) | PureOp::Param(..) | PureOp::BlockParam(..))
                | Op::Pseudo(PseudoOp::LoadResult(..) | PseudoOp::CallResult(..))
        )
    })
}

fn class_type(egraph: &EGraph, class: ClassId) -> Type {
    egraph
        .class(egraph.unionfind.find_immutable(class))
        .ty
        .clone()
}

/// The condition codes a `cmov` can test in one instruction.
fn is_integer_cc(cc: CondCode) -> bool {
    !matches!(
        cc,
        CondCode::Parity | CondCode::NotParity | CondCode::OrdEq | CondCode::UnordNe
    )
}

/// The flags a branch on `cond` tests. A comparison already is one; a bare
/// integer is the truthiness test `cond != 0`, which the builder gives the
/// branch's `Ne`.
fn flags_of(egraph: &mut EGraph, cond: ClassId) -> ClassId {
    let ty = class_type(egraph, cond);
    if ty == Type::Flags {
        return cond;
    }
    let zero = egraph.add(ENode {
        op: Op::Pure(PureOp::Iconst(0, ty.clone())),
        children: smallvec![],
    });
    egraph.add(ENode {
        op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
        children: smallvec![cond, zero],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::{FunctionBuilder, Value};

    /// `entry: branch (p0 > 0) -> T, F; T: jump J(t); F: jump J(f); J(x): ret x`,
    /// with `t` and `f` built inside their arms by the closures.
    fn diamond(
        t: impl FnOnce(&mut FunctionBuilder, Value) -> Value,
        f: impl FnOnce(&mut FunctionBuilder, Value) -> Value,
    ) -> (Function, EGraph) {
        let mut b = FunctionBuilder::new("d", &[Type::I64, Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p[0], zero);
        let bt = b.create_block();
        let bf = b.create_block();
        let (bj, x) = b.create_block_with_params(&[Type::I64]);
        b.branch(cond, bt, bf, &[], &[]);
        b.set_block(bt);
        let tv = t(&mut b, p[1]);
        b.jump(bj, &[tv]);
        b.set_block(bf);
        let fv = f(&mut b, p[1]);
        b.jump(bj, &[fv]);
        b.set_block(bj);
        b.ret(Some(x[0]));
        let mut func = b.finalize().expect("diamond");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        (func, egraph)
    }

    fn entry_jump_args(func: &Function) -> Option<Vec<ClassId>> {
        match func.blocks[0].ops.last() {
            Some(EffectfulOp::Jump { args, .. }) => Some(args.class_ids().collect()),
            _ => None,
        }
    }

    fn is_select(egraph: &EGraph, class: ClassId) -> bool {
        let canon = egraph.unionfind.find_immutable(class);
        egraph
            .class(canon)
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Pure(PureOp::Select(_))))
    }

    #[test]
    fn a_diamond_of_constants_becomes_a_select() {
        let (mut func, mut egraph) =
            diamond(|b, _| b.iconst(1, Type::I64), |b, _| b.iconst(2, Type::I64));
        assert!(run_ifconv(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), 2, "both arms are gone");
        let args = entry_jump_args(&func).expect("the branch is a jump");
        assert!(is_select(&egraph, args[0]));
    }

    #[test]
    fn a_parameter_is_free_to_speculate() {
        let (mut func, mut egraph) = diamond(|_, p| p, |b, _| b.iconst(7, Type::I64));
        assert!(run_ifconv(&mut func, &mut egraph));
    }

    #[test]
    fn an_arm_that_computes_stays_a_branch() {
        // A division would run on the path the program never took.
        let (mut func, mut egraph) = diamond(
            |b, p| {
                let three = b.iconst(3, Type::I64);
                b.sdiv(p, three)
            },
            |b, _| b.iconst(2, Type::I64),
        );
        assert!(!run_ifconv(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), 4);
    }

    #[test]
    fn an_arm_with_a_store_stays_a_branch() {
        let (mut func, mut egraph) = diamond(
            |b, p| {
                b.store(p, p);
                b.iconst(1, Type::I64)
            },
            |b, _| b.iconst(2, Type::I64),
        );
        assert!(!run_ifconv(&mut func, &mut egraph));
    }

    #[test]
    fn a_triangle_becomes_a_select() {
        // entry: branch (p0 > 0) -> T, J(p1); T: jump J(5)
        let mut b = FunctionBuilder::new("t", &[Type::I64, Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p[0], zero);
        let bt = b.create_block();
        let (bj, x) = b.create_block_with_params(&[Type::I64]);
        b.branch(cond, bt, bj, &[], &[p[1]]);
        b.set_block(bt);
        let five = b.iconst(5, Type::I64);
        b.jump(bj, &[five]);
        b.set_block(bj);
        b.ret(Some(x[0]));
        let mut func = b.finalize().expect("triangle");
        let mut egraph = func.egraph.take().expect("builder attaches an e-graph");

        assert!(run_ifconv(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), 2);
        let args = entry_jump_args(&func).expect("the branch is a jump");
        assert!(is_select(&egraph, args[0]));
    }

    #[test]
    fn an_arm_another_block_reaches_stays() {
        // T is also the loop's back-edge target from J, so deleting it would
        // strand J's edge.
        let mut b = FunctionBuilder::new("s", &[Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p[0], zero);
        let bt = b.create_block();
        let bf = b.create_block();
        let (bj, x) = b.create_block_with_params(&[Type::I64]);
        b.branch(cond, bt, bf, &[], &[]);
        b.set_block(bt);
        let one = b.iconst(1, Type::I64);
        b.jump(bj, &[one]);
        b.set_block(bf);
        let two = b.iconst(2, Type::I64);
        b.jump(bj, &[two]);
        b.set_block(bj);
        let again = b.icmp(CondCode::Slt, x[0], zero);
        let exit = b.create_block();
        b.branch(again, bt, exit, &[], &[]);
        b.set_block(exit);
        b.ret(Some(x[0]));
        let mut func = b.finalize().expect("shared arm");
        let mut egraph = func.egraph.take().expect("builder attaches an e-graph");

        assert!(!run_ifconv(&mut func, &mut egraph));
    }
}
