//! A branch on a condition read out as a value branches on the condition.
//!
//! C has no boolean type, so a frontend lowers `a < b` used as a value, and the
//! short-circuit operands of `&&` and `||`, to `select(a < b, 1, 0)` -- and then
//! a branch that tests the result against zero:
//!
//! ```text
//! v = select(Slt, cmp(a, b), 1, 0)          branch Slt cmp(a, b) -> T, F
//! branch Ne icmp(v, 0) -> T, F         =>
//! ```
//!
//! The value is built only to be tested, and the test recovers the flags it was
//! built from. Left alone, the machine code does exactly that: `setl`, `movzx`,
//! `test`, `jne` -- three instructions between the compare and the branch that
//! sit on the path a mispredicted branch waits for. Rewriting the branch to read
//! the select's flags removes them, and once nothing else uses the select it is
//! gone too.
//!
//! # Polarity
//!
//! `egraph::algebraic::tested_condition` decides which way round the branch now
//! reads the flags, and is shared with the rule that unwinds the same shape
//! where it is a value rather than a branch condition.
//!
//! Applied per branch until nothing changes, so a condition materialized twice
//! -- `(a < b) != 0` as a value, tested again -- unwinds to the compare.

use crate::egraph::EGraph;
use crate::egraph::algebraic::{tested_condition, zero_test};
use crate::ir::effectful::{EffOperand, EffectfulOp};
use crate::ir::function::Function;

/// Rewrite every branch on a materialized condition. Returns whether any
/// branch changed.
pub(super) fn run_branch_cond(func: &mut Function, egraph: &EGraph) -> bool {
    let mut changed = false;
    for block in &mut func.blocks {
        let Some(EffectfulOp::Branch { cond, cc, .. }) = block.ops.last_mut() else {
            continue;
        };
        while let Some((flags, new_cc)) = tested_condition(egraph, cond.class(), *cc) {
            *cond = EffOperand::Class(flags);
            *cc = new_cc;
            changed = true;
        }
    }
    changed
}

/// Branch on `a == b` where a branch tests `a - b == 0`, and on `a == -k` where
/// it tests `a + k == 0`, so that the subtraction's own flags can serve it. See
/// [`zero_test`]. Returns whether any branch changed.
pub(super) fn run_zero_tests(func: &mut Function, egraph: &mut EGraph) -> bool {
    let mut changed = false;
    for block in &mut func.blocks {
        let Some(EffectfulOp::Branch { cond, cc, .. }) = block.ops.last_mut() else {
            continue;
        };
        if let Some(flags) = zero_test(egraph, cond.class(), *cc) {
            *cond = EffOperand::Class(flags);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::condcode::CondCode;
    use crate::ir::op::ClassId;
    use crate::ir::types::Type;

    /// `branch cc icmp(select(Slt, cmp(p0, p1), t, f), 0)`, built the way a
    /// frontend lowers a condition used as a value.
    fn branch_on_select(cc: CondCode, t: i64, f: i64) -> (Function, EGraph, ClassId) {
        let mut b = FunctionBuilder::new("b", &[Type::I32, Type::I32], &[Type::I32]);
        let p = b.params().to_vec();
        let flags = b.icmp(CondCode::Slt, p[0], p[1]);
        let (tv, fv) = (b.iconst(t, Type::I32), b.iconst(f, Type::I32));
        let v = b.select(CondCode::Slt, flags, tv, fv);
        let zero = b.iconst(0, Type::I32);
        let test = b.icmp(cc, v, zero);
        let (bt, bf) = (b.create_block(), b.create_block());
        b.branch(test, bt, bf, &[], &[]);
        for (blk, r) in [(bt, p[0]), (bf, p[1])] {
            b.set_block(blk);
            b.ret(Some(r));
        }
        let mut func = b.finalize().expect("branch on select");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        (func, egraph, flags.0)
    }

    fn entry_branch(func: &Function) -> (ClassId, CondCode) {
        match func.blocks[0].ops.last() {
            Some(EffectfulOp::Branch { cond, cc, .. }) => (cond.class(), *cc),
            other => panic!("entry ends in {other:?}"),
        }
    }

    #[test]
    fn a_one_zero_select_tested_nonzero_is_its_condition() {
        let (mut func, egraph, flags) = branch_on_select(CondCode::Ne, 1, 0);
        assert!(run_branch_cond(&mut func, &egraph));
        assert_eq!(entry_branch(&func), (flags, CondCode::Slt));
    }

    #[test]
    fn a_zero_one_select_or_an_eq_test_inverts_it() {
        for (cc, t, f) in [(CondCode::Ne, 0, 1), (CondCode::Eq, 1, 0)] {
            let (mut func, egraph, flags) = branch_on_select(cc, t, f);
            assert!(run_branch_cond(&mut func, &egraph));
            assert_eq!(
                entry_branch(&func),
                (flags, CondCode::Sge),
                "{cc:?} {t} {f}"
            );
        }
    }

    #[test]
    fn a_zero_test_of_a_difference_becomes_a_comparison_for_equality_only() {
        for (cc, rewritten) in [(CondCode::Ne, true), (CondCode::Slt, false)] {
            let mut b = FunctionBuilder::new("z", &[Type::I32, Type::I32], &[Type::I32]);
            let p = b.params().to_vec();
            let d = b.sub(p[0], p[1]);
            let zero = b.iconst(0, Type::I32);
            let test = b.icmp(cc, d, zero);
            let (bt, bf) = (b.create_block(), b.create_block());
            b.branch(test, bt, bf, &[], &[]);
            for (blk, r) in [(bt, p[0]), (bf, d)] {
                b.set_block(blk);
                b.ret(Some(r));
            }
            let mut func = b.finalize().expect("branch on a difference");
            let mut egraph = func.egraph.take().expect("builder attaches an e-graph");
            assert_eq!(run_zero_tests(&mut func, &mut egraph), rewritten, "{cc:?}");
            let nodes = &egraph.class(entry_branch(&func).0).nodes;
            assert_eq!(
                nodes.iter().any(|n| n.children[..] == [p[0].0, p[1].0]),
                rewritten,
                "{cc:?}"
            );
        }
    }

    #[test]
    fn arms_that_agree_leave_the_branch_alone() {
        let (mut func, egraph, _) = branch_on_select(CondCode::Ne, 2, 5);
        assert!(!run_branch_cond(&mut func, &egraph));
    }
}
