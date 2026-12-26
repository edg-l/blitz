//! Loop-carried store-to-load forwarding: a load of what the previous
//! iteration stored takes the stored value from a register instead.
//!
//! `grid[i] = (grid[i] + grid[i - 1] + carry) & 1023` reads, at `i`, the value
//! it wrote at `i - 1`. Through memory that is a store-to-load forward on every
//! iteration's dependence chain, about five cycles on Zen 3 before the add can
//! start; `gcc` keeps the stored value in a register (its predictive
//! commoning), and on `nested_carried` that is 147M cycles against 89M.
//!
//! The rewrite carries the stored value as a new header parameter: the back
//! edges pass the store's value, the preheader passes one load of the first
//! iteration's location, and the load in the body is the parameter.
//!
//! # When it holds
//!
//! - **The load's address is the store's, one iteration back.** Both are linear
//!   in one counter over loop-invariant leaves ([`loop_linear_form`]), with the
//!   same leaves and the load's constant short by exactly the store's step.
//!   Or the loop leaves the address alone, as in `*sum = *sum + a[i]`, and the load comes
//!   before the store. That one is taken in innermost loops, where the wait
//!   for the store is the round.
//! - **The store runs on every iteration**: its block dominates every back
//!   edge. A conditional store leaves the location holding an older value.
//! - **Nothing else in the loop writes the location**: no call, and no other
//!   store that `AliasInfo::may_alias` the load. The store itself writes the
//!   current iteration's address, never the one being read.
//! - **The first iteration's value can be had on entry** ([`Seed`]). The preheader runs even
//!   when the loop does not, so a load there has to be one the program makes
//!   anyway, or one inside a stack slot. Where neither is known, the load goes behind a copy of
//!   the loop's own test.
//!
//! The store stays in the loop. Memory then holds what it always did, and whatever else the loop
//! reads may overlap it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

use super::alias::AliasInfo;
use super::cfg::{BlockList, compute_idom, compute_rpo, dominates, predecessor_indices};
use super::indvar::{
    Linear, entry_values, header_edges, induction_vars, is_invariant, linear_form,
    loop_linear_form, push_header_arg, rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

/// Carry every value a loop stores and reads back one iteration later.
/// Returns whether anything changed.
pub(super) fn run_carry(func: &mut Function, egraph: &mut EGraph) -> bool {
    let trace = crate::trace::enabled_for("carry", &func.name);
    let mut changed = false;
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    let mut loops = detect_loops(func);
    let mut idom = Vec::new();
    // Innermost first, as `detect_loops` orders headers outermost first.
    while let Some(loop_info) = loops
        .iter()
        .rfind(|l| !seen.contains(&func.blocks[l.header_idx].id))
    {
        seen.insert(func.blocks[loop_info.header_idx].id);
        let blocks = func.blocks.len();
        if idom.len() != blocks {
            idom = compute_idom(func, &compute_rpo(func));
        }
        let innermost = !loops.iter().any(|l| {
            l.header_idx != loop_info.header_idx && loop_info.body.contains(&l.header_idx)
        });
        match carry_loop(func, egraph, loop_info, innermost, &idom, trace) {
            Ok(n) => {
                changed |= n > 0;
                if trace {
                    eprintln!(
                        "[carry] fn={} header={}: {n} load(s) carried",
                        func.name, loop_info.header_idx
                    );
                }
            }
            Err(why) if trace => eprintln!(
                "[carry] fn={} header={}: {why}",
                func.name, loop_info.header_idx
            ),
            Err(_) => {}
        }
        // The blocks put in front of a loop belong to the loops around it, whose turn is next.
        if func.blocks.len() != blocks {
            loops = detect_loops(func);
        }
    }
    changed
}

/// A load or store of the loop body: where it is and what it names.
#[derive(Clone)]
struct Access {
    block: usize,
    op: usize,
    addr: ClassId,
    /// The stored value, or the load's result.
    value: ClassId,
    ty: Type,
    line: Line,
}

/// The loads and the stores of a loop, in the order of its blocks.
struct Accesses {
    loads: Vec<Access>,
    stores: Vec<Access>,
}

/// Returns the loads and stores of the loop, or why it is not one to look at.
fn accesses(func: &Function, loop_info: &LoopInfo) -> Result<Accesses, &'static str> {
    let mut loads: Vec<Access> = Vec::new();
    let mut stores: Vec<Access> = Vec::new();
    for &block in &loop_info.body {
        for (op, effect) in func.blocks[block].ops.iter().enumerate() {
            match effect {
                EffectfulOp::Load {
                    addr, result, ty, ..
                } => loads.push(Access {
                    block,
                    op,
                    addr: addr.class(),
                    value: result.class(),
                    ty: ty.clone(),
                    line: effect.line(),
                }),
                EffectfulOp::Store { addr, val, ty, .. } => stores.push(Access {
                    block,
                    op,
                    addr: addr.class(),
                    value: val.class(),
                    ty: ty.clone(),
                    line: effect.line(),
                }),
                EffectfulOp::Call { .. } => return Err("a call may write any memory"),
                EffectfulOp::Sync { .. } => {
                    return Err("a volatile or atomic access orders the others");
                }
                _ => {}
            }
        }
    }
    Ok(Accesses { loads, stores })
}

/// Pairs each load with the store whose previous iteration it reads, when no
/// other store can have written those bytes in between.
fn pairs_of(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    loop_defined: &BTreeSet<ClassId>,
    Accesses { loads, stores }: &Accesses,
    innermost: bool,
    idom: &[Option<usize>],
) -> Vec<(Access, Access)> {
    let ivs = induction_vars(func, egraph, loop_info);
    let param_steps: BTreeMap<ClassId, i64> = ivs.iter().map(|iv| (iv.class, iv.step)).collect();
    let alias = AliasInfo::new();
    let mut invariant_cache: HashMap<ClassId, bool> = HashMap::new();

    let every_iteration = |s: &Access| {
        loop_info
            .latches
            .iter()
            .all(|&latch| dominates(s.block, latch, idom))
    };

    let others_clear = |store: &Access, load: &Access| {
        stores.iter().all(|other| {
            (other.block, other.op) == (store.block, store.op)
                || !alias.may_alias(other.addr, load.addr, egraph)
        })
    };
    let before = |load: &Access, store: &Access| {
        if load.block == store.block {
            load.op < store.op
        } else {
            dominates(load.block, store.block, idom)
        }
    };

    let mut pairs: Vec<(Access, Access)> = Vec::new();
    for load in loads {
        let addr = egraph.find_immutable(load.addr);
        if innermost
            && is_invariant(
                egraph,
                addr,
                &param_steps,
                loop_defined,
                &mut invariant_cache,
            )
            && let Some(store) = stores.iter().find(|store| {
                egraph.find_immutable(store.addr) == addr
                    && store.ty == load.ty
                    && every_iteration(store)
                    && before(load, store)
                    && others_clear(store, load)
            })
        {
            pairs.push((load.clone(), store.clone()));
            continue;
        }
        let paired = ivs.iter().filter(|iv| iv.step != 0).find_map(|iv| {
            let mut form = |c: ClassId| {
                loop_linear_form(
                    egraph,
                    c,
                    iv,
                    &param_steps,
                    loop_defined,
                    &mut invariant_cache,
                )
            };
            let read = form(load.addr)?;
            stores.iter().find_map(|store| {
                if store.ty != load.ty || !every_iteration(store) {
                    return None;
                }
                let written = form(store.addr)?;
                let per_iteration = written.coefficient(iv.class).checked_mul(iv.step)?;
                let one_back = written.constant.checked_sub(per_iteration)?;
                let reads_previous =
                    per_iteration != 0 && read.terms == written.terms && read.constant == one_back;
                (reads_previous && others_clear(store, load)).then(|| store.clone())
            })
        });
        if let Some(store) = paired {
            pairs.push((load.clone(), store));
        }
    }
    pairs
}

fn carry_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    innermost: bool,
    idom: &[Option<usize>],
    trace: bool,
) -> Result<usize, &'static str> {
    if loop_info.header_idx == 0 {
        return Err("the entry block has no preheader to seed from");
    }

    let found = accesses(func, loop_info)?;
    if found.loads.is_empty() || found.stores.is_empty() {
        return Err("no load and store to pair");
    }

    let loop_defined = collect_loop_defined_classes(func, egraph, loop_info);
    let pairs = pairs_of(
        func,
        egraph,
        loop_info,
        &loop_defined,
        &found,
        innermost,
        idom,
    );
    if pairs.is_empty() {
        return Err("no load reads what the previous iteration stored");
    }

    let edges = header_edges(func, egraph, loop_info).ok_or("no single preheader")?;
    let entry = entry_values(func, egraph, loop_info, &edges).ok_or("no entry values")?;
    let header_id = func.blocks[loop_info.header_idx].id;

    let preds = predecessor_indices(func);
    // Every seed's kind is settled before the first is made, since a test puts blocks in front
    // of the header.
    let mut seeded = Vec::new();
    let test = entry_test(func, egraph, loop_info, &entry, &loop_defined);
    for (load, store) in pairs {
        let mut memo = HashMap::new();
        let addr = rebuild_at_entry(egraph, load.addr, &entry, &loop_defined, &mut memo);
        let seed = addr.and_then(|addr| {
            let after_test = test
                .as_ref()
                .is_some_and(|t| leads_to(func, t.inside, load.block));
            let runs_first = leads_to(func, header_id, load.block);
            if let Some(known) =
                known_on_entry(func, egraph, &preds, edges.preheader_idx, addr, &load.ty)
            {
                Some(known)
            } else if runs_first || inside_one_slot(func, egraph, addr, &load.ty) {
                Some(Seed::Load(addr))
            } else {
                (after_test && zero(&load.ty).is_some()).then_some(Seed::LoadIfEntered(addr))
            }
        });
        match seed {
            Some(seed) => seeded.push((load, store, seed)),
            None if trace => eprintln!(
                "[carry]   {:?} kept: its first value is not to be had on entry",
                load.addr
            ),
            None => {}
        }
    }
    if seeded.is_empty() {
        return Err("no first value to carry");
    }
    let (preheader_idx, seeds) = make_seeds(func, egraph, edges.preheader_idx, test, &seeded);

    let mut removed: Vec<(usize, usize)> = Vec::new();
    for ((load, store, _), seed) in seeded.into_iter().zip(seeds) {
        let param_idx = func.blocks[loop_info.header_idx].param_types.len() as u32;
        func.blocks[loop_info.header_idx]
            .param_types
            .push(load.ty.clone());
        let carried = egraph.add_op(
            PureOp::BlockParam(header_id, param_idx, load.ty.clone()),
            &[],
        );
        push_header_arg(func, preheader_idx, header_id, seed);
        for &latch in &edges.latch_indices {
            push_header_arg(func, latch, header_id, store.value);
        }

        // The load is the parameter now; its placeholder has no producer left.
        let placeholder = egraph
            .class(egraph.unionfind.find_immutable(load.value))
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Pseudo(PseudoOp::LoadResult(..))))
            .map(|n| n.op.clone());
        egraph.merge(load.value, carried);
        egraph.rebuild();
        if let Some(op) = placeholder {
            egraph.remove_result_placeholder(&op);
        }
        removed.push((load.block, load.op));
    }

    // Highest index first, so each removal leaves the others' indices valid.
    removed.sort_unstable_by(|a, b| b.cmp(a));
    for &(block, op) in &removed {
        func.blocks[block].ops.remove(op);
    }
    Ok(removed.len())
}

/// Where the value a load reads in the first iteration comes from.
enum Seed {
    /// The block in front of the loop has it already.
    Value(ClassId),
    /// A load of this address in front of the loop.
    Load(ClassId),
    /// The same, made only when the loop runs.
    LoadIfEntered(ClassId),
}

/// The value at `addr`, or the right to load it, from the last access of it before the end of
/// `block`, in it or in the blocks that lead to it alone.
///
/// A load of what the block reads or writes itself reads mapped memory. A call in between
/// could unmap it.
fn known_on_entry(
    func: &Function,
    egraph: &EGraph,
    preds: &[BlockList],
    block: usize,
    addr: ClassId,
    ty: &Type,
) -> Option<Seed> {
    // A block of a loop that nothing enters leads back to itself.
    let line = std::iter::successors(Some(block), |&b| match preds[b][..] {
        [only] => Some(only),
        _ => None,
    })
    .take(func.blocks.len());
    let alias = AliasInfo::new();
    let addr = egraph.find_immutable(addr);
    let mut overwritten = false;
    for op in line.flat_map(|b| func.blocks[b].ops.iter().rev()) {
        let (at, value, of) = match op {
            EffectfulOp::Load {
                addr, result, ty, ..
            } => (addr, result, ty),
            EffectfulOp::Store { addr, val, ty, .. } => (addr, val, ty),
            EffectfulOp::Call { .. } | EffectfulOp::Sync { .. } => return None,
            _ => continue,
        };
        if egraph.find_immutable(at.class()) == addr && of == ty {
            return Some(if overwritten {
                Seed::Load(addr)
            } else {
                Seed::Value(value.class())
            });
        }
        let writes = matches!(op, EffectfulOp::Store { .. });
        overwritten |= writes && alias.may_alias(at.class(), addr, egraph);
    }
    None
}

/// The loop's test as it goes on entry.
struct EntryTest {
    /// The header's branch over the values the loop is entered with.
    cond: ClassId,
    cc: CondCode,
    /// The block of the loop it goes on to.
    inside: BlockId,
    line: Line,
}

/// Whether whatever runs `from` goes on to run `block`: only jumps lie between.
fn leads_to(func: &Function, from: BlockId, block: usize) -> bool {
    let mut at = from;
    for _ in 0..func.blocks.len() {
        let Some(found) = func.blocks.iter().position(|b| b.id == at) else {
            return false;
        };
        if found == block {
            return true;
        }
        let Some(EffectfulOp::Jump { target, .. }) = func.blocks[found].ops.last() else {
            return false;
        };
        at = *target;
    }
    false
}

/// The header's test on entry, or `None` where the header does more than test or both ways
/// stay in the loop.
fn entry_test(
    func: &Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    entry: &BTreeMap<ClassId, ClassId>,
    loop_defined: &BTreeSet<ClassId>,
) -> Option<EntryTest> {
    let [
        EffectfulOp::Branch {
            cond,
            cc,
            bb_true,
            bb_false,
            line,
            ..
        },
    ] = func.blocks[loop_info.header_idx].ops.as_slice()
    else {
        return None;
    };
    let stays = |id: BlockId| loop_info.body.iter().any(|&b| func.blocks[b].id == id);
    let (cc, inside) = match (stays(*bb_true), stays(*bb_false)) {
        (true, false) => (*cc, *bb_true),
        (false, true) => (cc.negated(), *bb_false),
        _ => return None,
    };
    let mut memo = HashMap::new();
    let cond = rebuild_at_entry(egraph, cond.class(), entry, loop_defined, &mut memo)?;
    Some(EntryTest {
        cond,
        cc,
        inside,
        line: *line,
    })
}

/// A constant to pass where the loop does not run and nothing reads the value.
fn zero(ty: &Type) -> Option<PureOp> {
    match ty {
        Type::F32 | Type::F64 => Some(PureOp::Fconst(0, ty.clone())),
        _ if ty.is_integer() && ty.bit_width() <= 64 => Some(PureOp::Iconst(0, ty.clone())),
        _ => None,
    }
}

/// Makes every seed's value in front of the loop. Returns the block that jumps to the header
/// now, and the values.
///
/// ```text
/// P: jump H(i0)   =>   P: branch test -> L, M(0);  L: v = load a; jump M(v);  M(v): jump H(i0)
/// ```
fn make_seeds(
    func: &mut Function,
    egraph: &mut EGraph,
    preheader: usize,
    test: Option<EntryTest>,
    seeded: &[(Access, Access, Seed)],
) -> (usize, Vec<ClassId>) {
    let load = |egraph: &mut EGraph, addr: ClassId, access: &Access| {
        let uid = egraph.fresh_effect_uid();
        let value = egraph.add_op(PseudoOp::LoadResult(uid, access.ty.clone()), &[]);
        let op = EffectfulOp::Load {
            addr: EffOperand::Class(addr),
            ty: access.ty.clone(),
            result: EffOperand::Class(value),
            within: None,
            line: access.line,
        };
        (value, op)
    };
    let guarded = |seed: &Seed| matches!(seed, Seed::LoadIfEntered(_));
    let test = test.filter(|_| seeded.iter().any(|(_, _, seed)| guarded(seed)));
    let blocks = test.map(|test| {
        let (loads, meet) = (func.fresh_block_id(), func.fresh_block_id());
        (test, BasicBlock::new(loads, Vec::new()), meet)
    });

    let mut values = Vec::new();
    let mut now = Vec::new();
    let (mut later, mut passed, mut zeros, mut types) = (vec![], vec![], vec![], vec![]);
    for (access, _, seed) in seeded {
        values.push(match (seed, &blocks) {
            (Seed::Value(value), _) => *value,
            (Seed::LoadIfEntered(addr), Some((_, _, meet))) => {
                let (value, op) = load(egraph, *addr, access);
                later.push(op);
                passed.push(value);
                let nothing = zero(&access.ty).expect("a guarded seed's type has a zero");
                zeros.push(egraph.add_op(nothing, &[]));
                types.push(access.ty.clone());
                let index = types.len() as u32 - 1;
                egraph.add_op(PureOp::BlockParam(*meet, index, access.ty.clone()), &[])
            }
            (Seed::Load(addr) | Seed::LoadIfEntered(addr), _) => {
                let (value, op) = load(egraph, *addr, access);
                now.push(op);
                value
            }
        });
    }
    let ops = &mut func.blocks[preheader].ops;
    let end = ops.pop().expect("a preheader ends in a jump");
    ops.extend(now);
    let Some((test, mut loads, meet)) = blocks else {
        ops.push(end);
        return (preheader, values);
    };
    ops.push(EffectfulOp::Branch {
        cond: EffOperand::Class(test.cond),
        cc: test.cc,
        bb_true: loads.id,
        bb_false: meet,
        true_args: TermArgs::default(),
        false_args: TermArgs::classes(zeros),
        line: test.line,
    });
    loads.ops = later;
    loads.ops.push(EffectfulOp::Jump {
        target: meet,
        args: TermArgs::classes(passed),
    });
    let mut meet = BasicBlock::new(meet, types);
    meet.ops.push(end);
    func.blocks.extend([loads, meet]);
    (func.blocks.len() - 1, values)
}

/// Whether `addr` is a constant offset into one stack slot, with a `ty`-wide
/// access there inside the slot: an access that reads mapped memory however
/// many times the loop runs.
fn inside_one_slot(func: &Function, egraph: &EGraph, addr: ClassId, ty: &Type) -> bool {
    let slot_of = |c: ClassId| match single_node(egraph, c).map(|n| &n.op) {
        Some(Op::Pseudo(PseudoOp::StackAddr(n))) => Some(*n),
        _ => None,
    };
    let Some(form) = linear_form(egraph, addr, &mut |leaf| {
        slot_of(leaf).map(|_| Linear::leaf(leaf))
    }) else {
        return false;
    };
    // Exactly one slot, counted once: `stack + 8`, not `2*stack` or nothing.
    let mut terms = form.terms.iter();
    let (Some((&leaf, 1)), None) = (terms.next(), terms.next()) else {
        return false;
    };
    let (Some(data), Some(width)) = (
        slot_of(leaf).and_then(|n| func.stack_slots.get(n as usize)),
        ty.byte_size(),
    ) else {
        return false;
    };
    (0..=i64::from(data.size) - width as i64).contains(&form.constant)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;

    #[test]
    fn an_access_is_inside_its_slot_only_with_its_last_byte() {
        for (offset, inside) in [
            (0, true),
            (12, true),
            (13, false),
            (-1, false),
            (i64::MAX, false),
        ] {
            let mut b = FunctionBuilder::new("f", &[], &[]);
            let slot = b.create_stack_slot(16, 8);
            let (base, offset_value) = (b.stack_addr(slot), b.iconst(offset, Type::I64));
            let addr = b.add(base, offset_value);
            b.ret(None);
            let mut func = b.finalize().expect("finalize");
            let egraph = func
                .egraph
                .take()
                .expect("a built function has its e-graph");
            let answer = inside_one_slot(&func, &egraph, addr.0, &Type::I32);
            assert_eq!(answer, inside, "offset {offset}");
        }
    }
}
