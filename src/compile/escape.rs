//! Which of a function's stack slots other code can reach.
//!
//! A slot escapes when a value computed from its address is stored, or passed to a
//! call. Loading and storing *through* an address is no escape. Each slot is judged on
//! its own: arithmetic that stays inside one object never arrives in another, so handing
//! out one array says nothing about the next.

use std::collections::{BTreeMap, BTreeSet};

use super::alias::{AddrBase, AliasInfo};
use super::barrier::terminator_edges;
use crate::egraph::EGraph;
use crate::ir::effectful::{EffOperand, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp};

/// Whether other code can still need the function's frame when its last call starts: it has the
/// address of a slot or can have that of what the function allocated on the stack, or returns
/// there a second time.
pub(super) fn frame_is_needed(func: &Function, egraph: &EGraph) -> bool {
    func.calls_returning_twice || func.moves_stack() || !escaped_slots(func, egraph).is_empty()
}

/// The slots that nothing but the function's own loads and stores reaches, each at an address
/// that names the slot. What one holds is known through calls and through stores to anywhere
/// else.
pub(super) fn private_slots(func: &Function, egraph: &EGraph, alias: &AliasInfo) -> BTreeSet<u32> {
    let mut private: BTreeSet<u32> = (0..func.stack_slots.len() as u32).collect();
    if private.is_empty() || func.calls_returning_twice {
        return BTreeSet::new();
    }
    for slot in escaped_slots(func, egraph) {
        private.remove(&slot);
    }
    let origins = slot_origins(func, egraph);
    for op in func.blocks.iter().flat_map(|block| &block.ops) {
        let (class, named) = match op {
            EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } => {
                let class = egraph.find_immutable(addr.class());
                let named = match alias.classify(class, egraph) {
                    AddrBase::StackSlot(slot) => Some(slot),
                    _ => None,
                };
                (class, named)
            }
            EffectfulOp::Sync { op, args, .. } if op.has_address() => {
                (egraph.find_immutable(args[0].class()), None)
            }
            _ => continue,
        };
        for slot in origins.get(&class).into_iter().flatten() {
            if named != Some(*slot) {
                private.remove(slot);
            }
        }
    }
    private
}

/// Every slot whose address other code may have.
pub(super) fn escaped_slots(func: &Function, egraph: &EGraph) -> BTreeSet<u32> {
    let mut escaped = BTreeSet::new();
    if func.stack_slots.is_empty() {
        return escaped;
    }
    let origins = slot_origins(func, egraph);
    let mut give = |class: ClassId| {
        escaped.extend(
            origins
                .get(&egraph.find_immutable(class))
                .into_iter()
                .flatten(),
        );
    };
    for op in func.blocks.iter().flat_map(|block| &block.ops) {
        match op {
            EffectfulOp::Store { val, .. } => give(val.class()),
            EffectfulOp::Call { args, .. } => args.iter().for_each(|arg| give(arg.class())),
            // Through its address, never storing it.
            EffectfulOp::Sync { op, args, .. } => {
                let values = args.iter().skip(usize::from(op.has_address()));
                values.map(EffOperand::class).for_each(&mut give);
            }
            EffectfulOp::Load { .. }
            | EffectfulOp::Branch { .. }
            | EffectfulOp::Jump { .. }
            | EffectfulOp::Switch { .. }
            | EffectfulOp::Ret { .. } => {}
        }
    }
    escaped
}

/// The slots whose address each class was computed from, however far back, followed
/// through block parameters. A class computed from none is absent.
fn slot_origins(func: &Function, egraph: &EGraph) -> BTreeMap<ClassId, BTreeSet<u32>> {
    let mut origins: BTreeMap<ClassId, BTreeSet<u32>> = BTreeMap::new();
    loop {
        let mut grew = false;
        let mut add = |origins: &mut BTreeMap<ClassId, BTreeSet<u32>>, to, slots: BTreeSet<u32>| {
            if !slots.is_empty() {
                let known = origins.entry(to).or_default();
                let before = known.len();
                known.extend(slots);
                grew |= known.len() != before;
            }
        };
        for index in 0..egraph.arena_len() {
            let id = ClassId(index as u32);
            if egraph.find_immutable(id) != id {
                continue;
            }
            let mut slots = BTreeSet::new();
            for node in &egraph.class(id).nodes {
                if let Op::Pseudo(PseudoOp::StackAddr(slot)) = node.op {
                    slots.insert(slot);
                }
                for &child in node.children.iter().filter(|&&c| c != ClassId::NONE) {
                    slots.extend(
                        origins
                            .get(&egraph.find_immutable(child))
                            .into_iter()
                            .flatten(),
                    );
                }
            }
            add(&mut origins, id, slots);
        }
        for (target, args) in func
            .blocks
            .iter()
            .filter_map(|b| b.ops.last())
            .flat_map(terminator_edges)
        {
            for (index, arg) in args.class_ids().enumerate() {
                if let Some(slots) = origins.get(&egraph.find_immutable(arg)).cloned()
                    && let Some(param) = egraph.block_param_class(target, index as u32)
                {
                    add(&mut origins, egraph.find_immutable(param), slots);
                }
            }
        }
        if !grew {
            return origins;
        }
    }
}
