//! What a loop loads, had before its first round.
//!
//! Two passes put a loaded value in a register over a whole loop: [`super::carry`], where the
//! previous round stored it, and [`super::load_hoist`], where nothing in the loop writes it.
//! Both need it in front of the loop. That block runs even when the loop does not, and
//! a load there may be one the program never makes, of an address that is not mapped. [`Entry::seed`]
//! says when it can be made and [`make_seeds`] makes it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::egraph::algebraic::eval_icmp;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

use super::alias::AliasInfo;
use super::cfg::BlockList;
use super::indvar::{Linear, linear_form, rebuild_at_entry, single_node};
use super::licm::LoopInfo;

/// A load or store of the loop body: where it is and what it names.
#[derive(Clone)]
pub(super) struct Access {
    pub block: usize,
    pub op: usize,
    pub addr: ClassId,
    /// The stored value, or the load's result.
    pub value: ClassId,
    pub ty: Type,
    pub line: Line,
}

impl Access {
    /// Whether the two are the same operation.
    pub(super) fn is(&self, other: &Access) -> bool {
        (self.block, self.op) == (other.block, other.op)
    }
}

/// The loads and the stores of a loop, in the order of its blocks.
pub(super) struct Accesses {
    pub loads: Vec<Access>,
    pub stores: Vec<Access>,
    /// Whether the loop calls anything.
    pub calls: bool,
}

/// Returns the loads and stores of the loop, or why it is not one to look at.
pub(super) fn accesses(func: &Function, loop_info: &LoopInfo) -> Result<Accesses, &'static str> {
    let mut loads: Vec<Access> = Vec::new();
    let mut stores: Vec<Access> = Vec::new();
    let mut calls = false;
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
                EffectfulOp::Call { .. } => calls = true,
                EffectfulOp::Sync { .. } => {
                    return Err("a volatile or atomic access orders the others");
                }
                _ => {}
            }
        }
    }
    Ok(Accesses {
        loads,
        stores,
        calls,
    })
}

/// Where a loop is entered.
pub(super) struct Entry<'a> {
    /// The block that jumps to the header, and does nothing else behind its last effect.
    pub preheader: usize,
    pub header: BlockId,
    pub test: Option<&'a EntryTest>,
    pub preds: &'a [BlockList],
}

impl Entry<'_> {
    /// How the loop can have, before its first round, what `load` reads there at `addr`. `None`
    /// where the program might not have made that load.
    pub(super) fn seed(
        &self,
        func: &Function,
        egraph: &EGraph,
        load: &Access,
        addr: ClassId,
    ) -> Option<Seed> {
        let known = known_on_entry(func, egraph, self.preds, self.preheader, addr, &load.ty);
        if known.is_some() {
            return known;
        }
        let entered = self
            .test
            .filter(|test| leads_to(func, test.inside, load.block));
        let runs = leads_to(func, self.header, load.block)
            || entered.is_some_and(|test| test.known == Some(true));
        if runs || inside_one_slot(func, egraph, addr, &load.ty) {
            return Some(Seed::Load(addr));
        }
        let guarded = entered.is_some_and(|test| test.known.is_none()) && zero(&load.ty).is_some();
        guarded.then_some(Seed::LoadIfEntered(addr))
    }
}

/// Puts `value` in the place of what `load` reads. The op itself is still to be removed.
pub(super) fn replace_load(egraph: &mut EGraph, load: &Access, value: ClassId) {
    // The placeholder has no producer left.
    let placeholder = egraph
        .class(egraph.unionfind.find_immutable(load.value))
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::Pseudo(PseudoOp::LoadResult(..))))
        .map(|n| n.op.clone());
    egraph.merge(load.value, value);
    egraph.rebuild();
    if let Some(op) = placeholder {
        egraph.remove_result_placeholder(&op);
    }
}

/// Removes the ops at `places`, each a block and an index in it.
pub(super) fn remove_ops(func: &mut Function, places: &mut [(usize, usize)]) {
    // Highest index first, so each removal leaves the others' indices valid.
    places.sort_unstable_by(|a, b| b.cmp(a));
    for &(block, op) in &*places {
        func.blocks[block].ops.remove(op);
    }
}

/// Where the value a load reads in the first iteration comes from.
pub(super) enum Seed {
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
pub(super) struct EntryTest {
    /// The header's branch over the values the loop is entered with.
    cond: ClassId,
    cc: CondCode,
    /// The block of the loop it goes on to.
    inside: BlockId,
    /// Whether it does, where both sides are constants.
    pub known: Option<bool>,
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
pub(super) fn entry_test(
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
    let known = single_node(egraph, cond)
        .filter(|node| matches!(node.op, Op::Pure(PureOp::Icmp(_))))
        .and_then(|node| {
            let side = |i: usize| Some(egraph.get_constant(node.children[i])?.0);
            eval_icmp(&cc, side(0)?, side(1)?)
        });
    Some(EntryTest {
        cond,
        cc,
        inside,
        known,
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
pub(super) fn make_seeds(
    func: &mut Function,
    egraph: &mut EGraph,
    preheader: usize,
    test: Option<EntryTest>,
    seeded: &[(Access, Seed)],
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
    let test = test.filter(|_| seeded.iter().any(|(_, seed)| guarded(seed)));
    let blocks = test.map(|test| {
        let (loads, meet) = (func.fresh_block_id(), func.fresh_block_id());
        (test, BasicBlock::new(loads, Vec::new()), meet)
    });

    let mut values = Vec::new();
    let mut now = Vec::new();
    let (mut later, mut passed, mut zeros, mut types) = (vec![], vec![], vec![], vec![]);
    for (access, seed) in seeded {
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
