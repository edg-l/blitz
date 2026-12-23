//! Store-to-load and load-to-load forwarding.
//!
//! Walks the blocks in reverse postorder and each block's `EffectfulOp` list forward,
//! maintaining a `PendingMem` table of address→value mappings. A block starts with what
//! every predecessor ends with. Forwarded loads are removed and their result classes are
//! unioned with the stored value classes.

use crate::compile::alias::AliasInfo;
use crate::compile::cfg::{compute_idom, compute_rpo, predecessor_indices};
use crate::egraph::egraph::EGraph;
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp};
use crate::ir::types::Type;

// ── PendingMem ────────────────────────────────────────────────────────────────

/// What memory is known to hold at one point.
///
/// Entries are `(canonical_addr, value_class, ty)`, scanned linearly.
#[derive(Clone)]
struct PendingMem {
    entries: Vec<(ClassId, ClassId, Type)>,
}

impl PendingMem {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// What memory holds on entry to a block with the predecessors `preds`, given what it
    /// holds at the end of each block visited so far.
    ///
    /// An entry survives when every predecessor has it with the same value. The value's
    /// definition dominates them all, and so this block too. A loop's header has a
    /// predecessor that is not visited yet and starts empty, since the body may store.
    fn at_entry(preds: &[usize], ends: &[Option<PendingMem>]) -> Self {
        let mut known = preds.iter().map(|&p| ends[p].as_ref());
        let Some(Some(first)) = known.next() else {
            return Self::new();
        };
        let mut mem = first.clone();
        for end in known {
            let Some(end) = end else {
                return Self::new();
            };
            mem.entries.retain(|entry| end.entries.contains(entry));
        }
        mem
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    /// Remove entries that may be clobbered by a store at `addr` of type `ty`.
    fn invalidate_may_alias(&mut self, addr: ClassId, ty: &Type, alias: &AliasInfo, eg: &EGraph) {
        self.entries.retain(|(entry_addr, _, entry_ty)| {
            !alias.store_clobbers_load(addr, ty.clone(), *entry_addr, entry_ty.clone(), eg)
        });
    }

    /// Record `(addr, val, ty)`, replacing an existing entry with the same
    /// canonical address and matching type.
    fn record(&mut self, addr: ClassId, val: ClassId, ty: Type, eg: &EGraph) {
        let canon = eg.unionfind.find_immutable(addr);
        // Replace existing entry with the same canonical addr + type.
        for entry in &mut self.entries {
            if entry.0 == canon && entry.2 == ty {
                entry.1 = val;
                return;
            }
        }
        self.entries.push((canon, val, ty));
    }

    /// Find a `must_alias` entry for `addr` with matching `ty`.
    fn lookup(&self, addr: ClassId, ty: &Type, alias: &AliasInfo, eg: &EGraph) -> Option<ClassId> {
        let canon = eg.unionfind.find_immutable(addr);
        for (entry_addr, val, entry_ty) in &self.entries {
            if entry_ty == ty && alias.must_alias(*entry_addr, canon, eg) {
                return Some(*val);
            }
        }
        None
    }
}

// ── Public entry point ────────────────────────────────────────────────────────

/// Run store-to-load and load-to-load forwarding.
///
/// Returns the number of loads forwarded (and thus removed).
pub fn run_forwarding(func: &mut Function, egraph: &mut EGraph, alias: &AliasInfo) -> usize {
    // Collect (block_idx, op_idx_to_remove, load_result_class, forwarded_val_class)
    // from all blocks, then apply unions and removals after iteration.
    let mut pending_unions: Vec<(ClassId, ClassId)> = Vec::new();
    // Per-block lists of op indices to remove.
    let mut removals: Vec<Vec<usize>> = vec![Vec::new(); func.blocks.len()];
    // `LoadResult(uid, ty)` placeholders whose backing `Load` op has been
    // removed. These must be stripped from the e-graph after unions apply so
    // extraction cannot pick a node with no producer.
    let mut dead_placeholders: Vec<Op> = Vec::new();

    let rpo = compute_rpo(func);
    // Of the blocks after the entry, the unreachable ones have no dominator. What follows a `return` in an arm is one until
    // DCE runs, and it still jumps to the join.
    let idom = compute_idom(func, &rpo);
    let mut preds = predecessor_indices(func);
    for block_preds in &mut preds {
        block_preds.retain(|p| *p == 0 || idom[*p].is_some());
    }
    let mut ends: Vec<Option<PendingMem>> = vec![None; func.blocks.len()];
    for b in rpo {
        let block = &func.blocks[b];
        let mut mem = PendingMem::at_entry(&preds[b], &ends);

        for (i, op) in block.ops.iter().enumerate() {
            match op {
                EffectfulOp::Store { addr, val, ty, .. } => {
                    let canon_addr = egraph.unionfind.find_immutable(addr.class());
                    mem.invalidate_may_alias(canon_addr, ty, alias, egraph);
                    mem.record(canon_addr, val.class(), ty.clone(), egraph);
                }

                EffectfulOp::Load {
                    addr, ty, result, ..
                } => {
                    let canon_addr = egraph.unionfind.find_immutable(addr.class());
                    if let Some(fwd_val) = mem.lookup(canon_addr, ty, alias, egraph) {
                        // Forward: union the load result with the stored value.
                        if crate::trace::enabled_for("alias", &func.name) {
                            eprintln!(
                                "[alias] forward bb{b} load-at-idx={i} result={} -> val={}",
                                result.class().0,
                                fwd_val.0
                            );
                        }
                        // Snapshot the LoadResult placeholder op for this load's
                        // result class before the merge makes it harder to find.
                        let canon_result = egraph.unionfind.find_immutable(result.class());
                        if let Some(node) = egraph
                            .class(canon_result)
                            .nodes
                            .iter()
                            .find(|n| matches!(n.op, Op::Pseudo(PseudoOp::LoadResult(_, _))))
                        {
                            dead_placeholders.push(node.op.clone());
                        }
                        pending_unions.push((result.class(), fwd_val));
                        removals[b].push(i);
                    } else {
                        // No forward: record load result so a subsequent same-addr
                        // load can be load-to-load forwarded.
                        mem.record(canon_addr, result.class(), ty.clone(), egraph);
                    }
                }

                // Call-barrier axiom: any call may read/write any memory. So may another
                // processor by the time a synchronizing access has run.
                EffectfulOp::Call { .. } | EffectfulOp::Sync { .. } => {
                    if crate::trace::enabled_for("alias", &func.name) {
                        eprintln!("[alias] forward bb{b} call-barrier clears PendingMem");
                    }
                    mem.clear();
                }

                // Terminators end the block; no action needed.
                EffectfulOp::Branch { .. } | EffectfulOp::Jump { .. } | EffectfulOp::Ret { .. } => {
                }
            }
        }
        ends[b] = Some(mem);
    }

    // Apply all unions.
    for (a, b) in &pending_unions {
        egraph.merge(*a, *b);
    }

    // Rebuild the e-graph once after all merges.
    if !pending_unions.is_empty() {
        egraph.rebuild();
    }

    // Strip LoadResult placeholders of removed Load ops from their (now-merged)
    // classes. If this is skipped, extraction may pick the placeholder node for
    // the merged class — but the effectful Load op that would have written the
    // vreg was removed, so the vreg is garbage.
    for op in &dead_placeholders {
        egraph.remove_result_placeholder(op);
    }

    // Remove forwarded load ops in reverse index order per block.
    let total = pending_unions.len();
    for (b, indices) in removals.iter().enumerate() {
        if indices.is_empty() {
            continue;
        }
        let block_ops = &mut func.blocks[b].ops;
        // Reverse order to keep earlier indices valid.
        for &idx in indices.iter().rev() {
            block_ops.remove(idx);
        }
    }

    total
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::alias::AliasInfo;
    use crate::egraph::egraph::EGraph;
    use crate::egraph::enode::ENode;
    use crate::ir::condcode::CondCode;
    use crate::ir::effectful::Line;
    use crate::ir::effectful::{EffOperand, EffectfulOp, TermArgs};
    use crate::ir::function::{BasicBlock, Function};
    use crate::ir::op::Op;
    use crate::ir::op::PureOp;
    use crate::ir::types::Type;

    fn stack_addr(eg: &mut EGraph, n: u32) -> ClassId {
        eg.add_op(PseudoOp::StackAddr(n), &[])
    }

    fn iconst_i64(eg: &mut EGraph, v: i64) -> ClassId {
        eg.add_op(PureOp::Iconst(v, Type::I64), &[])
    }

    fn load_result_class(eg: &mut EGraph, uid: u32, ty: Type) -> ClassId {
        eg.add_op(PseudoOp::LoadResult(uid, ty), &[])
    }

    fn make_func_with_block(ops: Vec<EffectfulOp>) -> Function {
        let mut func = Function::new("test", vec![], vec![]);
        let mut bb = BasicBlock::new(0, vec![]);
        bb.ops = ops;
        func.blocks.push(bb);
        func.next_block_id = 1;
        func
    }

    /// Store(s0, 42); Load(s0) → load forwarded to 42.
    #[test]
    fn store_then_load_same_slot_forwarded() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let val42 = iconst_i64(&mut eg, 42);
        let load_res = load_result_class(&mut eg, 1, Type::I64);

        let store_op = EffectfulOp::Store {
            addr: EffOperand::Class(s0),
            val: EffOperand::Class(val42),
            ty: Type::I64,
            line: Line::NONE,
        };
        let load_op = EffectfulOp::Load {
            addr: EffOperand::Class(s0),
            ty: Type::I64,
            result: EffOperand::Class(load_res),
            line: Line::NONE,
        };
        let ret_op = EffectfulOp::Ret {
            val: None,
            line: Line::NONE,
        };

        let mut func = make_func_with_block(vec![store_op, load_op, ret_op]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        assert_eq!(count, 1, "one load should be forwarded");
        // The load op must be removed from the block.
        assert_eq!(func.blocks[0].ops.len(), 2, "only store and ret remain");
        // The load result should now be in the same e-class as val42.
        let canon_res = eg.unionfind.find_immutable(load_res);
        let canon_val = eg.unionfind.find_immutable(val42);
        assert_eq!(canon_res, canon_val, "load result merged with stored value");
    }

    /// Store(s0, 42); Load(s1) → no forward (different slots).
    #[test]
    fn store_then_load_different_slot_no_forward() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let s1 = stack_addr(&mut eg, 1);
        let val42 = iconst_i64(&mut eg, 42);
        let load_res = load_result_class(&mut eg, 2, Type::I64);

        let mut func = make_func_with_block(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(val42),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s1),
                ty: Type::I64,
                result: EffOperand::Class(load_res),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        assert_eq!(count, 0);
        assert_eq!(func.blocks[0].ops.len(), 3, "no ops removed");
    }

    /// Store(s0, 42); Call foo(); Load(s0) → no forward (call barrier).
    #[test]
    fn call_barrier_prevents_forward() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let val42 = iconst_i64(&mut eg, 42);
        let load_res = load_result_class(&mut eg, 3, Type::I64);

        let mut func = make_func_with_block(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(val42),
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
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(load_res),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        assert_eq!(count, 0, "call barrier must block forwarding");
        assert_eq!(func.blocks[0].ops.len(), 4, "no ops removed");
    }

    /// Store(s0, i64_val); Load(s0) as I32 → no forward (type mismatch).
    #[test]
    fn type_mismatch_prevents_forward() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let val = iconst_i64(&mut eg, 99);
        let load_res = load_result_class(&mut eg, 4, Type::I32);

        let mut func = make_func_with_block(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(val),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I32,
                result: EffOperand::Class(load_res),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        // I64 store vs I32 load: store_clobbers_load returns true (mismatched
        // widths are conservative), so the store IS invalidated. But lookup
        // requires exact type match, so the load won't find a match.
        // The store was invalidated, entry removed — lookup returns None.
        assert_eq!(count, 0, "type mismatch: no forwarding");
        assert_eq!(func.blocks[0].ops.len(), 3, "no ops removed");
    }

    /// Two consecutive Load(s0) → second eliminated, unioned with first.
    #[test]
    fn load_to_load_forwarding() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let load1 = load_result_class(&mut eg, 5, Type::I64);
        let load2 = load_result_class(&mut eg, 6, Type::I64);

        let mut func = make_func_with_block(vec![
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(load1),
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(load2),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        assert_eq!(count, 1, "second load forwarded to first");
        assert_eq!(func.blocks[0].ops.len(), 2, "second load op removed");
        let c1 = eg.unionfind.find_immutable(load1);
        let c2 = eg.unionfind.find_immutable(load2);
        assert_eq!(c1, c2, "load results merged");
    }

    /// Store(s0, a); Store(s0, b); Load(s0) → load forwards to b.
    #[test]
    fn second_store_overwrites_first() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let val_a = iconst_i64(&mut eg, 10);
        let val_b = iconst_i64(&mut eg, 20);
        let load_res = load_result_class(&mut eg, 7, Type::I64);

        let mut func = make_func_with_block(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(val_a),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(val_b),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(load_res),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        assert_eq!(count, 1, "load forwarded to second store");
        // load_res should be merged with val_b
        let c_res = eg.unionfind.find_immutable(load_res);
        let c_b = eg.unionfind.find_immutable(val_b);
        assert_eq!(c_res, c_b, "load result merged with second stored value");
    }

    /// Regression: after forwarding Load -> Iconst and removing the Load op,
    /// the `LoadResult` placeholder must be stripped from the merged class AND
    /// from the memo. Without this, extraction can pick the placeholder and
    /// the lowerer emits no writer for the vreg (garbage value).
    #[test]
    fn forward_to_constant_strips_placeholder_node() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let val = iconst_i64(&mut eg, 60);
        let load_res = load_result_class(&mut eg, 42, Type::I64);

        let mut func = make_func_with_block(vec![
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(val),
                ty: Type::I64,
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(load_res),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);
        assert_eq!(count, 1);

        let canon = eg.unionfind.find_immutable(load_res);
        let has_placeholder = eg
            .class(canon)
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Pseudo(PseudoOp::LoadResult(_, _))));
        assert!(
            !has_placeholder,
            "dead LoadResult must be stripped from merged class"
        );
        let key = ENode {
            op: Op::Pseudo(PseudoOp::LoadResult(42, Type::I64)),
            children: smallvec::SmallVec::new(),
        };
        assert!(
            !eg.memo.contains_key(&key),
            "dead LoadResult must be removed from memo"
        );
    }

    /// Three consecutive loads from the same address: the last two are
    /// forwarded to the first; only one real load op remains.
    #[test]
    fn three_consecutive_loads_collapsed_to_one() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let r1 = load_result_class(&mut eg, 1, Type::I64);
        let r2 = load_result_class(&mut eg, 2, Type::I64);
        let r3 = load_result_class(&mut eg, 3, Type::I64);

        let mut func = make_func_with_block(vec![
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(r1),
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(r2),
                line: Line::NONE,
            },
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(r3),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);
        assert_eq!(count, 2, "two loads forwarded");
        assert_eq!(func.blocks[0].ops.len(), 2, "only first load + ret remain");
        // All three should now share a canonical class.
        let c1 = eg.unionfind.find_immutable(r1);
        let c2 = eg.unionfind.find_immutable(r2);
        let c3 = eg.unionfind.find_immutable(r3);
        assert_eq!(c1, c2);
        assert_eq!(c2, c3);
    }

    /// Forwarding must succeed even when a non-aliasing store to a different
    /// slot sits between the store and the load.
    #[test]
    fn non_aliasing_store_does_not_invalidate() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let s1 = stack_addr(&mut eg, 1);
        let a = iconst_i64(&mut eg, 100);
        let b = iconst_i64(&mut eg, 200);
        let r = load_result_class(&mut eg, 9, Type::I64);

        let mut func = make_func_with_block(vec![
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
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(r),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);
        assert_eq!(count, 1, "load forwarded past non-aliasing store");
        assert_eq!(
            eg.unionfind.find_immutable(r),
            eg.unionfind.find_immutable(a)
        );
    }

    /// After forwarding, a Store whose value is a load result gets its value
    /// class canonicalized to the forwarded-from class. This verifies that
    /// chained rewrites (load forward then load reused elsewhere) are
    /// consistent after a single rebuild.
    #[test]
    fn chained_load_forward_consistent_after_rebuild() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let s1 = stack_addr(&mut eg, 1);
        let val = iconst_i64(&mut eg, 7);
        let r1 = load_result_class(&mut eg, 1, Type::I64);
        let r2 = load_result_class(&mut eg, 2, Type::I64);

        let mut func = make_func_with_block(vec![
            // store s0 <- 7
            EffectfulOp::Store {
                addr: EffOperand::Class(s0),
                val: EffOperand::Class(val),
                ty: Type::I64,
                line: Line::NONE,
            },
            // load s0 -> r1 (forwards to 7)
            EffectfulOp::Load {
                addr: EffOperand::Class(s0),
                ty: Type::I64,
                result: EffOperand::Class(r1),
                line: Line::NONE,
            },
            // store s1 <- r1 (which is now forwarded to 7)
            EffectfulOp::Store {
                addr: EffOperand::Class(s1),
                val: EffOperand::Class(r1),
                ty: Type::I64,
                line: Line::NONE,
            },
            // load s1 -> r2 (forwards to r1, which forwards to 7)
            EffectfulOp::Load {
                addr: EffOperand::Class(s1),
                ty: Type::I64,
                result: EffOperand::Class(r2),
                line: Line::NONE,
            },
            EffectfulOp::Ret {
                val: None,
                line: Line::NONE,
            },
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);
        assert_eq!(count, 2, "two loads forwarded");
        let c_val = eg.unionfind.find_immutable(val);
        assert_eq!(eg.unionfind.find_immutable(r1), c_val);
        assert_eq!(eg.unionfind.find_immutable(r2), c_val);
    }

    /// A load in `blocks[from]` and one in `blocks[to]` of the same slot, with a store of
    /// another value in `blocks[store]` between them. Returns whether the second is gone.
    fn second_load_forwarded(
        edges: &[&[u32]],
        from: usize,
        to: usize,
        store: Option<usize>,
    ) -> bool {
        let mut eg = EGraph::new();
        let slot = stack_addr(&mut eg, 0);
        let flags = eg.add_op(PureOp::Param(0, Type::Flags), &[]);
        let other = iconst_i64(&mut eg, 9);
        let mut func = Function::new("test", vec![], vec![]);
        for (b, targets) in edges.iter().enumerate() {
            let mut block = BasicBlock::new(b as u32, vec![]);
            if b == from || b == to {
                let result = load_result_class(&mut eg, b as u32, Type::I64);
                block.ops.push(EffectfulOp::Load {
                    addr: EffOperand::Class(slot),
                    ty: Type::I64,
                    result: EffOperand::Class(result),
                    line: Line::NONE,
                });
            }
            if store == Some(b) {
                block.ops.push(EffectfulOp::Store {
                    addr: EffOperand::Class(slot),
                    val: EffOperand::Class(other),
                    ty: Type::I64,
                    line: Line::NONE,
                });
            }
            block.ops.push(match **targets {
                [] => EffectfulOp::Ret {
                    val: None,
                    line: Line::NONE,
                },
                [target] => EffectfulOp::Jump {
                    target,
                    args: TermArgs::default(),
                },
                [bb_true, bb_false, ..] => EffectfulOp::Branch {
                    cond: EffOperand::Class(flags),
                    cc: CondCode::Eq,
                    bb_true,
                    bb_false,
                    true_args: TermArgs::default(),
                    false_args: TermArgs::default(),
                    line: Line::NONE,
                },
            });
            func.blocks.push(block);
        }
        run_forwarding(&mut func, &mut eg, &AliasInfo::new()) == 1
    }

    const DIAMOND: &[&[u32]] = &[&[1, 2], &[3], &[3], &[]];

    #[test]
    fn an_arm_and_the_join_reuse_what_the_branch_loaded() {
        assert!(second_load_forwarded(DIAMOND, 0, 1, None));
        assert!(second_load_forwarded(DIAMOND, 0, 3, None));
    }

    #[test]
    fn a_store_in_either_arm_stops_the_join() {
        assert!(!second_load_forwarded(DIAMOND, 0, 3, Some(1)));
        assert!(!second_load_forwarded(DIAMOND, 0, 3, Some(2)));
    }

    #[test]
    fn a_load_in_one_arm_does_not_reach_the_join_or_the_other_arm() {
        assert!(!second_load_forwarded(DIAMOND, 1, 3, None));
        assert!(!second_load_forwarded(DIAMOND, 1, 2, None));
    }

    #[test]
    fn an_unreachable_predecessor_is_ignored() {
        let edges: &[&[u32]] = &[&[1], &[3], &[3], &[]];
        assert!(second_load_forwarded(edges, 0, 3, Some(2)));
    }

    #[test]
    fn a_loop_header_forgets_since_its_body_may_store() {
        let edges: &[&[u32]] = &[&[1], &[2, 3], &[1], &[]];
        assert!(!second_load_forwarded(edges, 0, 1, Some(2)));
        assert!(second_load_forwarded(edges, 1, 3, Some(2)));
    }
}
