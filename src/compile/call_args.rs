//! Names of their own for the stack arguments of calls with more arguments than registers.

use std::collections::BTreeMap;

use crate::egraph::extract::VReg;
use crate::ir::effectful::EffectfulOp;
use crate::ir::op::{Op, PseudoOp};
use crate::ir::source::Line;
use crate::regalloc::coloring::planned_colors;
use crate::regalloc::slots::SlotOwner;
use crate::regalloc::{CallArgVRegs, slot_bytes};
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;
use crate::x86::abi::ArgLoc;
use crate::x86::reg::RegClass;

use super::state::FnState;

/// Gives a value that a call passes on the stack a name of its own there, where the value is
/// also in `call_args.in_reg` and the call reads such values in more places than there are
/// registers.
///
/// Both allocators can leave a stack argument in memory, and decide that by VReg. A value that
/// some call, this one or another, wants in a register is not one they can. Twenty values
/// passed twice, in another order the second time, then need a register each at both calls.
/// Places count and not values, since the splitter reloads a value for each place.
///
/// The name comes from a store and a load in front of the call. Of a copy, coalescing would make
/// one name again.
pub(super) fn split_stack_arguments(st: &mut FnState, call_args: &mut CallArgVRegs) {
    for (block_idx, block) in st.func.blocks.iter().enumerate() {
        // The calls of a schedule are in the order of the block's.
        let mut at = 0;
        for op in &block.ops {
            let EffectfulOp::Call { arg_tys, conv, .. } = op else {
                continue;
            };
            at += st.schedules[block_idx][at..]
                .iter()
                .position(|inst| inst.op.is_call())
                .expect("a schedule has every call of its block");
            let locs = conv.assign_args(arg_tys);
            at += split_at_call(st, call_args, block_idx, at, &locs) + 1;
        }
    }
}

/// Does so for the call at `at` of a schedule. Returns how many instructions went before it.
fn split_at_call(
    st: &mut FnState,
    call_args: &mut CallArgVRegs,
    block_idx: usize,
    at: usize,
    locs: &[ArgLoc],
) -> usize {
    let operands = st.schedules[block_idx][at].operands.clone();
    let class_of = |st: &FnState, v: VReg| st.vreg_types[&v].reg_class();
    let is_overfull = |class: RegClass| {
        let in_class = |v: &&VReg| call_args.in_reg.contains(v) && class_of(st, **v) == class;
        let places = operands.iter().filter(in_class).count() as u32;
        places >= planned_colors(class, st.frame_pointer)
    };
    let overfull = [RegClass::GPR, RegClass::XMM].map(|class| (class, is_overfull(class)));

    let mut inserted = Vec::new();
    let mut names: BTreeMap<VReg, VReg> = BTreeMap::new();
    for (idx, loc) in locs.iter().enumerate() {
        let v = operands[idx];
        let class = class_of(st, v);
        let on_stack = !matches!(loc, ArgLoc::Reg(_));
        if !on_stack || !call_args.in_reg.contains(&v) || !overfull.contains(&(class, true)) {
            continue;
        }
        let name = *names.entry(v).or_insert_with(|| {
            let bytes = slot_bytes(v, &st.vreg_types);
            let slot = st.slots.alloc_bytes(SlotOwner::Splitter, bytes);
            let (sink, name) = (st.fresh_vreg(), st.fresh_vreg());
            st.vreg_types.insert(name, st.vreg_types[&v].clone());
            for (op, dst, operands) in [
                (PseudoOp::spill_store(slot, class), sink, vec![v]),
                (PseudoOp::spill_load(slot, class), name, vec![]),
            ] {
                inserted.push(ScheduledInst {
                    op: Op::Pseudo(op),
                    dst,
                    operands,
                    line: Line::NONE,
                });
            }
            name
        });
        st.schedules[block_idx][at].operands[idx] = name;
    }
    if !names.is_empty() {
        trace::fired("stack-argument-name");
        call_args.on_stack.extend(names.into_values());
    }
    let count = inserted.len();
    st.schedules[block_idx].splice(at..at, inserted);
    count
}
