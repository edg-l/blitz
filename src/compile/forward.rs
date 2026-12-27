//! Store-to-load and load-to-load forwarding.
//!
//! Walks the blocks in reverse postorder and each block's `EffectfulOp` list forward,
//! maintaining a `PendingMem` table of address→value mappings. A block starts with what
//! every predecessor ends with. Forwarded loads are removed and their result classes are
//! unioned with the stored value classes.
//!
//! **A load need not be as wide as the store.** C copies a small struct whole and reads its
//! members one at a time. A narrower load is a piece of the stored value. A narrower store to a
//! stack slot goes into the wider value known there, and a load of a slot takes its bytes from
//! several stores. In other memory only the low piece of one value is taken: a load
//! costs no more than the shift that would replace it.
//!
//! **Nor of the same kind.** A union moves the bits of a float into an integer and back. The
//! bits then go from one register file to the other and not through memory, where the load
//! would wait for the store.
//!
//! **What a slot holds before anything is stored** is undefined, and the choice here is zero.
//!
//! A slot that only the function reaches keeps what is known of it through calls and through
//! stores to addresses that are not known ([`private_slots`]).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use crate::compile::accesses::{Access, Accesses, Place};
use crate::compile::alias::AliasInfo;
use crate::compile::cfg::{compute_idom, compute_rpo, predecessor_indices};
use crate::compile::escape::private_slots;
use crate::egraph::egraph::EGraph;
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;

// ── PendingMem ────────────────────────────────────────────────────────────────

/// What memory is known to hold at one point: the value class of each access.
#[derive(Clone)]
struct PendingMem {
    known: Accesses<ClassId>,
    /// The bytes of each slot, one bit each, that nothing has been stored to on any way here.
    /// Only the first [`TRACKED`] are followed.
    unset: BTreeMap<u32, u64>,
}

/// How many bytes of a stack slot `PendingMem::unset` follows.
const TRACKED: i64 = 64;

/// The most stores a load is put together from.
const MOST_PIECES: usize = 4;

/// The bits of `PendingMem::unset` for `bytes`. Those it does not follow have none.
fn byte_mask(bytes: &Range<i64>) -> u64 {
    let below = |n: i64| match n.clamp(0, TRACKED) {
        TRACKED => u64::MAX,
        n => (1 << n) - 1,
    };
    below(bytes.end) & !below(bytes.start)
}

/// The constant `bits` cut to `ty`, in the form a constant of the type is kept in.
fn constant(egraph: &mut EGraph, bits: u64, ty: &Type) -> ClassId {
    let above = 64 - ty.bit_width();
    let value = (bits << above) as i64 >> above;
    egraph.add_op(PureOp::Iconst(value, ty.clone()), &[])
}

/// The integer `val` of type `from` shifted down by `down` bits, as a `to`, shifted up by `up`.
fn piece(
    egraph: &mut EGraph,
    val: ClassId,
    (from, to): (&Type, &Type),
    (down, up): (i64, i64),
) -> ClassId {
    let mut val = val;
    if down > 0 {
        let by = constant(egraph, down as u64, from);
        val = egraph.add_op(PureOp::Shr, &[val, by]);
    }
    if from.bit_width() > to.bit_width() {
        val = egraph.add_op(PureOp::Trunc(to.clone()), &[val]);
    } else if from.bit_width() < to.bit_width() {
        val = egraph.add_op(PureOp::Zext(to.clone()), &[val]);
    }
    if up > 0 {
        let by = constant(egraph, up as u64, to);
        val = egraph.add_op(PureOp::Shl, &[val, by]);
    }
    val
}

/// The integer type with the bits of the scalar `ty`, `ty` itself for an integer.
fn bits_type(ty: &Type) -> Option<Type> {
    match ty {
        Type::F32 => Some(Type::I32),
        Type::F64 => Some(Type::I64),
        ty => ty.is_integer().then(|| ty.clone()),
    }
}

/// The bits of `val` as a `to`, for two types of one width.
fn bitcast(egraph: &mut EGraph, val: ClassId, from: &Type, to: &Type) -> ClassId {
    if from == to {
        return val;
    }
    egraph.add_op(PureOp::Bitcast(to.clone()), &[val])
}

impl PendingMem {
    fn new() -> Self {
        Self {
            known: Accesses::new(),
            unset: BTreeMap::new(),
        }
    }

    /// What memory holds where the function starts.
    fn at_start(func: &Function) -> Self {
        let slots = 0..func.stack_slots.len() as u32;
        Self {
            known: Accesses::new(),
            unset: slots.map(|slot| (slot, u64::MAX)).collect(),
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
            mem.known.keep_shared(&end.known);
            for (slot, bytes) in &mut mem.unset {
                *bytes &= end.unset.get(slot).copied().unwrap_or(0);
            }
        }
        mem
    }

    /// Forgets all that other code may have written.
    fn clear_but(&mut self, private: &BTreeSet<u32>) {
        self.known.clear_but(private);
        self.unset.retain(|slot, _| private.contains(slot));
    }

    /// Records a store of `val`.
    fn store(
        &mut self,
        (place, addr, ty): (&Place, ClassId, &Type),
        val: ClassId,
        private: &BTreeSet<u32>,
        egraph: &mut EGraph,
    ) {
        let wider = self.wider_with(place, ty, val, egraph);
        self.known.drop_overlapping(place, private);
        self.record(place, addr, ty, val);
        for (place, access) in wider {
            self.record(&place, access.addr, &access.ty, access.held);
        }
        match (place.slot(), place.in_slot(egraph)) {
            (Some(_), Some((slot, bytes))) => {
                if let Some(unset) = self.unset.get_mut(&slot) {
                    *unset &= !byte_mask(&bytes);
                }
            }
            (Some(slot), None) => {
                self.unset.remove(&slot);
            }
            (None, _) => self.unset.retain(|slot, _| private.contains(slot)),
        }
    }

    /// The wider scalars known of a stack slot that a store of `val` changes a part of, with
    /// that part replaced.
    fn wider_with(
        &self,
        place: &Place,
        ty: &Type,
        val: ClassId,
        egraph: &mut EGraph,
    ) -> Vec<(Place, Access<ClassId>)> {
        let Some(bits) = bits_type(ty).filter(|_| place.slot().is_some()) else {
            return Vec::new();
        };
        let bytes = place.bytes();
        let mut found = Vec::new();
        for (offset, access) in self.known.overlapping(place) {
            let width = access.ty.byte_size().map_or(0, |width| width as i64);
            let holds = offset <= bytes.start && bytes.end <= offset + width;
            if holds && bits_type(&access.ty).is_some() && access.ty.bit_width() > ty.bit_width() {
                found.push((place.moved_to(offset, width), access.clone()));
            }
        }
        for (wide, access) in &mut found {
            let up = 8 * (bytes.start - wide.bytes().start);
            let replaced = (u64::MAX >> (64 - ty.bit_width())) << up;
            let wide_bits = bits_type(&access.ty).expect("only scalars were found");
            let keep = constant(egraph, !replaced, &wide_bits);
            let held = bitcast(egraph, access.held, &access.ty, &wide_bits);
            let kept = egraph.add_op(PureOp::And, &[held, keep]);
            let val = bitcast(egraph, val, ty, &bits);
            let part = piece(egraph, val, (&bits, &wide_bits), (0, up));
            let whole = egraph.add_op(PureOp::Or, &[kept, part]);
            access.held = bitcast(egraph, whole, &wide_bits, &access.ty);
        }
        found
    }

    /// What a load of the scalar type `ty` at `place` reads, put together from what is known.
    fn assemble(&self, place: &Place, ty: &Type, egraph: &mut EGraph) -> Option<ClassId> {
        let bits = bits_type(ty)?;
        let bytes = place.bytes();
        let slot = place.in_slot(egraph).map(|(slot, _)| slot);
        let unset = slot.and_then(|slot| self.unset.get(&slot).copied());
        let known: Vec<(Range<i64>, &Access<ClassId>)> = (self.known.overlapping(place))
            .filter(|(_, access)| bits_type(&access.ty).is_some())
            .filter_map(|(offset, access)| {
                Some((offset..offset + access.ty.byte_size()? as i64, access))
            })
            .collect();
        // Each value the load takes bytes of, the byte of it they start at, and where in the
        // load they go.
        let mut pieces: Vec<(&Access<ClassId>, i64, i64)> = Vec::new();
        let mut at = bytes.start;
        while at < bytes.end {
            let covering = known.iter().filter(|(range, _)| range.contains(&at));
            // The one that reaches furthest, and of those the one that needs the least shift.
            let best = covering.max_by_key(|(range, _)| (range.end.min(bytes.end), range.start));
            if let Some((range, access)) = best {
                pieces.push((access, at - range.start, at - bytes.start));
                at = range.end;
            } else if byte_mask(&(at..at + 1)) & unset.unwrap_or(0) != 0 {
                at += 1;
            } else {
                return None;
            }
        }
        let low_piece = matches!(pieces[..], [(_, 0, 0)]);
        if pieces.len() > MOST_PIECES || (slot.is_none() && !low_piece) {
            return None;
        }
        if (pieces.iter()).any(|(access, ..)| access.ty.is_float() != ty.is_float()) {
            crate::trace::fired("float-bits-forwarded");
        }
        // A value ends where the next one starts, and is clear above that once it is widened.
        let mut whole = None;
        for (access, from, to) in pieces {
            let held_bits = bits_type(&access.ty).expect("only scalars are known here");
            let held = bitcast(egraph, access.held, &access.ty, &held_bits);
            let part = piece(egraph, held, (&held_bits, &bits), (8 * from, 8 * to));
            whole = Some(match whole {
                Some(whole) => egraph.add_op(PureOp::Or, &[whole, part]),
                None => part,
            });
        }
        let whole = whole.unwrap_or_else(|| constant(egraph, 0, &bits));
        Some(bitcast(egraph, whole, &bits, ty))
    }

    /// Records that `place`, where the address is the canonical `addr`, holds `val`,
    /// replacing what an access of the same address and type held.
    fn record(&mut self, place: &Place, addr: ClassId, ty: &Type, val: ClassId) {
        let accesses = self.known.at_mut(place);
        match accesses.iter_mut().find(|a| a.addr == addr && a.ty == *ty) {
            Some(access) => access.held = val,
            None => accesses.push(Access {
                addr,
                ty: ty.clone(),
                held: val,
            }),
        }
    }

    /// The value held by an access of the canonical address `addr` and type `ty`.
    fn lookup(&self, place: &Place, addr: ClassId, ty: &Type) -> Option<ClassId> {
        let mut accesses = self.known.at(place).iter();
        let same = accesses.find(|a| a.addr == addr && a.ty == *ty);
        same.map(|access| access.held)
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
    let private = private_slots(func, egraph, alias);
    let mut ends: Vec<Option<PendingMem>> = vec![None; func.blocks.len()];
    for b in rpo {
        let block = &func.blocks[b];
        let mut mem = if b == 0 && preds[b].is_empty() {
            PendingMem::at_start(func)
        } else {
            PendingMem::at_entry(&preds[b], &ends)
        };

        for (i, op) in block.ops.iter().enumerate() {
            match op {
                EffectfulOp::Store { addr, val, ty, .. } => {
                    let canon_addr = egraph.unionfind.find_immutable(addr.class());
                    let place = Place::new(canon_addr, ty, alias, egraph);
                    mem.store((&place, canon_addr, ty), val.class(), &private, egraph);
                }

                EffectfulOp::Load {
                    addr, ty, result, ..
                } => {
                    let canon_addr = egraph.unionfind.find_immutable(addr.class());
                    let place = Place::new(canon_addr, ty, alias, egraph);
                    let known = mem.lookup(&place, canon_addr, ty);
                    if let Some(fwd_val) = known.or_else(|| mem.assemble(&place, ty, egraph)) {
                        // The next load of it finds the value and does not build it again.
                        mem.record(&place, canon_addr, ty, fwd_val);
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
                        mem.record(&place, canon_addr, ty, result.class());
                    }
                }

                // Call-barrier axiom: any call may read/write any memory. So may another
                // processor by the time a synchronizing access has run.
                EffectfulOp::Call { .. } | EffectfulOp::Sync { .. } => {
                    if crate::trace::enabled_for("alias", &func.name) {
                        eprintln!("[alias] forward bb{b} call-barrier clears PendingMem");
                    }
                    mem.clear_but(&private);
                }

                // Terminators end the block; no action needed.
                EffectfulOp::Branch { .. }
                | EffectfulOp::Jump { .. }
                | EffectfulOp::Switch { .. }
                | EffectfulOp::Ret { .. } => {}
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

    // Remove forwarded load ops. The indices of a block ascend.
    let total = pending_unions.len();
    for (b, indices) in removals.iter().enumerate() {
        if indices.is_empty() {
            continue;
        }
        let block_ops = &mut func.blocks[b].ops;
        let mut index = 0..;
        block_ops.retain(|_| {
            let at = index.next().expect("the range has no end");
            indices.binary_search(&at).is_err()
        });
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
    use crate::ir::call_conv::CallConv;
    use crate::ir::condcode::CondCode;
    use crate::ir::effectful::{Callee, EffOperand, EffectfulOp, TermArgs};
    use crate::ir::function::{BasicBlock, Function};
    use crate::ir::op::Op;
    use crate::ir::op::PureOp;
    use crate::ir::source::Line;
    use crate::ir::types::Type;
    use crate::test_utils::{jump, load, ret, store};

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

        let store_op = store(s0, val42, Type::I64);
        let load_op = load(s0, Type::I64, load_res);
        let ret_op = ret();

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
            store(s0, val42, Type::I64),
            load(s1, Type::I64, load_res),
            ret(),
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
            store(s0, val42, Type::I64),
            EffectfulOp::Call {
                callee: Callee::Symbol("foo".to_string()),
                args: vec![],
                arg_tys: vec![],
                ret_tys: vec![],
                results: vec![],
                conv: CallConv::SysV,
                variadic: false,
                must_tail: false,
                line: Line::NONE,
            },
            load(s0, Type::I64, load_res),
            ret(),
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        assert_eq!(count, 0, "call barrier must block forwarding");
        assert_eq!(func.blocks[0].ops.len(), 4, "no ops removed");
    }

    /// Store(s0, i64_val); Load(s0) as I32 → the low half of the value.
    #[test]
    fn narrower_load_takes_a_piece() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let val = iconst_i64(&mut eg, 99);
        let load_res = load_result_class(&mut eg, 4, Type::I32);

        let mut func = make_func_with_block(vec![
            store(s0, val, Type::I64),
            load(s0, Type::I32, load_res),
            ret(),
        ]);
        let ai = AliasInfo::new();
        let count = run_forwarding(&mut func, &mut eg, &ai);

        assert_eq!(count, 1, "the load is a truncation");
        assert_eq!(func.blocks[0].ops.len(), 2, "the load is gone");
    }

    /// Two consecutive Load(s0) → second eliminated, unioned with first.
    #[test]
    fn load_to_load_forwarding() {
        let mut eg = EGraph::new();
        let s0 = stack_addr(&mut eg, 0);
        let load1 = load_result_class(&mut eg, 5, Type::I64);
        let load2 = load_result_class(&mut eg, 6, Type::I64);

        let mut func = make_func_with_block(vec![
            load(s0, Type::I64, load1),
            load(s0, Type::I64, load2),
            ret(),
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
            store(s0, val_a, Type::I64),
            store(s0, val_b, Type::I64),
            load(s0, Type::I64, load_res),
            ret(),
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
            store(s0, val, Type::I64),
            load(s0, Type::I64, load_res),
            ret(),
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
            load(s0, Type::I64, r1),
            load(s0, Type::I64, r2),
            load(s0, Type::I64, r3),
            ret(),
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
            store(s0, a, Type::I64),
            store(s1, b, Type::I64),
            load(s0, Type::I64, r),
            ret(),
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
            store(s0, val, Type::I64),
            // load s0 -> r1 (forwards to 7)
            load(s0, Type::I64, r1),
            // store s1 <- r1 (which is now forwarded to 7)
            store(s1, r1, Type::I64),
            // load s1 -> r2 (forwards to r1, which forwards to 7)
            load(s1, Type::I64, r2),
            ret(),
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
        store_in: Option<usize>,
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
                block.ops.push(load(slot, Type::I64, result));
            }
            if store_in == Some(b) {
                block.ops.push(store(slot, other, Type::I64));
            }
            block.ops.push(match **targets {
                [] => ret(),
                [target] => jump(target),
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
