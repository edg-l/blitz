//! Intra-block dead store elimination.
//!
//! Walks each block's `EffectfulOp` list forward, tracking stores that
//! haven't yet been observed (by a may-aliasing load or call) or killed
//! (by a later must-aliasing store that fully covers them).
//!
//! A "later covers earlier" decision requires two things:
//! 1. The two addresses must-alias (canonical e-class equality).
//! 2. The later store's byte width is at least the earlier store's width.
//!
//! Rule 2 keeps us correct when, e.g., an `I64` store is followed by an
//! `I32` store at the same address: only the low 4 bytes are overwritten,
//! so the upper 4 bytes of the earlier write are still observable.

use crate::compile::alias::AliasInfo;
use crate::egraph::egraph::EGraph;
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::Function;
use crate::ir::op::ClassId;
use crate::ir::types::Type;

/// Run intra-block dead store elimination. Returns the number of stores removed.
pub fn run_dse(func: &mut Function, egraph: &EGraph, alias: &AliasInfo) -> usize {
    let mut total_eliminated = 0;
    for block in func.blocks.iter_mut() {
        // Stores we've seen whose value hasn't yet been observed or killed.
        // (op_index, canonical_address, type).
        let mut pending: Vec<(usize, ClassId, Type)> = Vec::new();
        // Indices of ops to remove after the scan.
        let mut to_remove: Vec<usize> = Vec::new();

        for (i, op) in block.ops.iter().enumerate() {
            match op {
                EffectfulOp::Store { addr, ty, .. } => {
                    let canon = egraph.unionfind.find_immutable(addr.class());
                    // A later store at a must-aliasing address kills earlier
                    // pending stores whose width it fully covers.
                    pending.retain(|(idx, paddr, pty)| {
                        if alias.must_alias(*paddr, canon, egraph) && later_covers_earlier(pty, ty)
                        {
                            if crate::trace::enabled_for("alias", &func.name) {
                                eprintln!(
                                    "[alias] dse bb-op{idx} store killed by later store at op{i}"
                                );
                            }
                            to_remove.push(*idx);
                            false
                        } else {
                            true
                        }
                    });
                    pending.push((i, canon, ty.clone()));
                }

                EffectfulOp::Load { addr, ty, .. } => {
                    let canon = egraph.unionfind.find_immutable(addr.class());
                    // Any pending store whose value this load may read is now
                    // observed — keep it.
                    pending.retain(|(_, paddr, pty)| {
                        !alias.store_clobbers_load(*paddr, pty.clone(), canon, ty.clone(), egraph)
                    });
                }

                // Calls may read any memory: all pending stores are live. A synchronizing
                // access can publish them to another processor.
                EffectfulOp::Call { .. } | EffectfulOp::Sync { .. } => pending.clear(),

                // Terminators end the block; successors (or the caller) may
                // observe the pending stores.
                EffectfulOp::Branch { .. } | EffectfulOp::Jump { .. } | EffectfulOp::Ret { .. } => {
                    pending.clear()
                }
            }
        }

        to_remove.sort_unstable();
        to_remove.dedup();
        for &idx in to_remove.iter().rev() {
            block.ops.remove(idx);
        }
        total_eliminated += to_remove.len();
    }
    total_eliminated
}

/// True if a later store of type `later` fully overwrites an earlier store of
/// type `earlier` at the same address. Requires the later width to be at least
/// the earlier width.
fn later_covers_earlier(earlier: &Type, later: &Type) -> bool {
    match (earlier.byte_size(), later.byte_size()) {
        (Some(e), Some(l)) => l >= e,
        _ => false,
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::egraph::EGraph;
    use crate::ir::effectful::Line;

    use crate::ir::effectful::{EffOperand, EffectfulOp};
    use crate::ir::function::{BasicBlock, Function};
    use crate::ir::op::{PseudoOp, PureOp};
    use crate::ir::types::Type;

    fn stack_addr(eg: &mut EGraph, n: u32) -> ClassId {
        eg.add_op(PseudoOp::StackAddr(n), &[])
    }

    fn iconst(eg: &mut EGraph, v: i64) -> ClassId {
        eg.add_op(PureOp::Iconst(v, Type::I64), &[])
    }

    fn load_result_class(eg: &mut EGraph, uid: u32, ty: Type) -> ClassId {
        eg.add_op(PseudoOp::LoadResult(uid, ty), &[])
    }

    fn make_func(ops: Vec<EffectfulOp>) -> Function {
        let mut func = Function::new("test", vec![], vec![]);
        let mut bb = BasicBlock::new(0, vec![]);
        bb.ops = ops;
        func.blocks.push(bb);
        func.next_block_id = 1;
        func
    }

    /// store(s0, a); store(s0, b); ret -> first store eliminated.
    #[test]
    fn same_width_consecutive_store_killed() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);

        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 1);
        assert_eq!(func.blocks[0].ops.len(), 2);
    }

    /// store(s0, I32); store(s0, I64); ret -> I32 eliminated (covered).
    #[test]
    fn wider_store_kills_narrower() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I32,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 1);
    }

    /// store(s0, I64); store(s0, I32); ret -> I64 NOT killed (upper 4 bytes
    /// of the I64 are still observable).
    #[test]
    fn narrower_store_does_not_kill_wider() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(b),
                ty: Type::I32,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 0);
    }

    /// store(s0, a); load(s0); store(s0, b); ret -> first store observed by
    /// the load, NOT killed.
    #[test]
    fn load_between_stores_saves_first() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let r = load_result_class(&mut eg, 1, Type::I64);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(r),
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 0);
    }

    /// store(s0, a); call; store(s0, b); ret -> call may read memory, first
    /// store NOT killed.
    #[test]
    fn call_between_stores_saves_first() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Call {
                func: "foo".to_string(),
                args: vec![],
                arg_tys: vec![],
                ret_tys: vec![],
                results: vec![],
                variadic: false,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 0);
    }

    /// store(s0, a); store(s1, b); store(s0, c); ret -> first store to s0 is
    /// killed by the later s0 store; s1 store unaffected.
    #[test]
    fn non_aliasing_store_ignored() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let s1 = stack_addr(&mut eg, 1);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let c = iconst(&mut eg, 30);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s1),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(c),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 1);
        // Order must be preserved for the surviving ops: s1 store + s0 store + ret.
        assert_eq!(func.blocks[0].ops.len(), 3);
        match &func.blocks[0].ops[0] {
            EffectfulOp::Store { addr, .. } => assert_eq!(addr.class(), s1),
            _ => panic!("expected s1 store"),
        }
    }

    /// store(a+0, ..); store(a+0, ..): different offsets would still must-alias
    /// only via canonical equality. Same-class case already covered; this test
    /// asserts that distinct canonical classes (different offsets) do NOT kill.
    #[test]
    fn same_base_different_offset_not_killed() {
        let mut eg = EGraph::new();
        let base = stack_addr(&mut eg, 0);
        let c0 = iconst(&mut eg, 0);
        let c8 = iconst(&mut eg, 8);
        let a0 = eg.add_op(PureOp::Add, &[base, c0]);
        let a8 = eg.add_op(PureOp::Add, &[base, c8]);
        let val = iconst(&mut eg, 42);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(a0),
                val: EffOperand::Class(val),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(a8),
                val: EffOperand::Class(val),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 0);
    }

    /// Chain of 3 stores at the same address with no intervening load/call:
    /// only the last survives.
    #[test]
    fn chain_of_stores_kills_all_but_last() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let c = iconst(&mut eg, 30);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(c),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 2);
        // Surviving ops: final store + ret.
        assert_eq!(func.blocks[0].ops.len(), 2);
        match &func.blocks[0].ops[0] {
            EffectfulOp::Store { val, .. } => assert_eq!(val.class(), c),
            _ => panic!("expected store of c"),
        }
    }

    /// Two independent store chains to disjoint slots are tracked
    /// independently: each slot's earlier store dies at its own later store.
    #[test]
    fn interleaved_stores_to_disjoint_slots() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let s1 = stack_addr(&mut eg, 1);
        let a = iconst(&mut eg, 1);
        let b = iconst(&mut eg, 2);
        let c = iconst(&mut eg, 3);
        let d = iconst(&mut eg, 4);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s1),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(c),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s1),
                val: EffOperand::Class(d),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        // First store to s0 killed, first store to s1 killed.
        assert_eq!(n, 2);
        assert_eq!(func.blocks[0].ops.len(), 3);
    }

    /// A store through a function parameter (unknown base) cannot be proven
    /// must-alias with another store to the same canonical class, but an
    /// immediate self-kill at canonical equality still works. This covers
    /// the "unknown base but canonical class equal" path.
    #[test]
    fn param_based_address_self_kill() {
        let mut eg = EGraph::new();
        let p = eg.add_op(PureOp::Param(0, Type::I64), &[]);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(p),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(p),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(n, 1, "same canonical param addr -> must_alias -> kill");
    }

    /// Regression: a load between two stores at different addresses cancels
    /// only the entries it may-aliases; entries to non-aliasing addresses
    /// must remain killable by later matching stores.
    #[test]
    fn load_at_other_slot_does_not_save_unrelated_store() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let s1 = stack_addr(&mut eg, 1);
        let a = iconst(&mut eg, 10);
        let b = iconst(&mut eg, 20);
        let r = load_result_class(&mut eg, 1, Type::I64);
        let mut func = make_func(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(a),
                ty: Type::I64,
                line: Line::NONE,
            },
            // Load from s1 must NOT save the pending store to s0.
            EffectfulOp::Load {
                addr: EffOperand::Class(s1),
                ty: Type::I64,
                result: EffOperand::Class(r),
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let n = run_dse(&mut func, &eg, &ai);
        assert_eq!(
            n, 1,
            "first store to s0 killed; load at s1 does not save it"
        );
    }
}
