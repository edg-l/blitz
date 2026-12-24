//! Splitting and register allocation: every VReg of the ordered schedules ends in
//! a register or a frame slot.

use crate::regalloc::coloring::RegisterFile;
use crate::x86::reg::RegSet;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::regalloc::coloring::planned_colors;
use crate::regalloc::fast::allocate_fast;
use crate::regalloc::global_liveness::compute_global_liveness;
use crate::regalloc::interference::VRegSet;
use crate::regalloc::{
    AllocRequest, Allocation, CallArgVRegs, MAX_GLOBAL_SPILL_ROUNDS, SlotAllocator, VRegBitSet,
    allocate_global,
};
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::reg::{Reg, RegClass};
use crate::{trace, verify};

use super::CompileError;
use super::barrier::{
    remove_terminator_arg_operands, terminator_arg_classes, terminator_arg_destinations,
    terminator_arg_operands, terminator_uses,
};
use super::cfg::{self, DomOrder, coalescing_candidates, collect_alloc_block_params};
use super::latency::latency_bound_blocks;
use super::precolor::{assign_param_vregs_from_map, call_arg_vregs, call_precolors};
use super::split::{
    MAX_SPLIT_ROUNDS, SlotSpilledParamInfo, SplitPlan, SplitRequest, apply_plan_to, cannot_colour,
    plan_splits, points_in_round,
};
use super::state::FnState;

/// What allocation reads that splitting does not change, but for the VRegs in
/// `call_arg_precolors`, which follow the reloads the splitter inserts.
struct FixedInputs {
    param_vregs: Vec<(VReg, Reg)>,
    call_arg_precolors: Vec<(VReg, Reg)>,
    call_args: CallArgVRegs,
    cfg_succs: Vec<smallvec::SmallVec<[usize; 2]>>,
    loop_depths: BTreeMap<VReg, u32>,
}

/// What allocation derives from the current schedules.
struct ScheduleInputs {
    /// The block parameters written at each block's entry.
    block_params: Vec<VRegSet>,
    /// The copies coalescing may remove, most valuable first.
    copy_pairs: Vec<(VReg, VReg)>,
}

impl ScheduleInputs {
    fn of(st: &FnState) -> Self {
        ScheduleInputs {
            block_params: collect_alloc_block_params(
                st.func,
                st.egraph,
                st.block_param_map,
                &st.class_to_vreg,
                &st.slot_params,
            ),
            // Read off the schedules, not the class map. A pure class is emitted
            // again in every block that needs it, so the map can answer with a
            // VReg defined in a block the edge never reaches.
            copy_pairs: coalescing_candidates(
                st.func,
                &st.schedules,
                st.egraph,
                &st.class_to_vreg,
                st.block_param_map,
            ),
        }
    }
}

/// The allocated function.
pub(super) struct Allocated {
    pub regs: Allocation,
    /// The parameters lowering finds in their ABI registers, needing no move.
    pub param_vregs: Vec<(VReg, Reg)>,
    /// The blocks [`latency_bound_blocks`] named, asked before any value was spilled.
    pub latency_bound: BTreeSet<usize>,
}

/// Allocates registers for the function, splitting live ranges until they fit.
pub(super) fn allocate(st: &mut FnState) -> Result<Allocated, CompileError> {
    let func = st.func;
    let overwritten_by = |op: &EffectfulOp| match op {
        EffectfulOp::Call { conv, .. } => conv.caller_saved(),
        _ => RegSet::EMPTY,
    };
    let overwritten = func.blocks[0].ops.iter().map(overwritten_by);
    let mut fixed = FixedInputs {
        param_vregs: assign_param_vregs_from_map(
            func,
            &st.class_to_vreg,
            st.egraph,
            overwritten.fold(RegSet::EMPTY, RegSet::union),
            &st.arg_locs,
        ),
        call_arg_precolors: call_precolors(func),
        call_args: call_arg_vregs(func),
        cfg_succs: cfg::successor_indices(func),
        loop_depths: cfg::compute_loop_depths(func, &st.schedules),
    };
    let latency_bound = if st.opts.enable_const_mul {
        latency_bound_blocks(st)
    } else {
        BTreeSet::new()
    };

    let fitted = if st.opts.enable_fast_regalloc {
        // Nothing is live across an instruction, so there is no pressure to split.
        None
    } else {
        split_until_it_colours(st, &mut fixed)
    };
    let (regs, inputs) = match fitted {
        Some(fitted) => fitted,
        None => {
            let inputs = ScheduleInputs::of(st);
            let regs = if st.opts.enable_fast_regalloc {
                run_allocator(st, &fixed, &inputs, allocate_fast)
            } else {
                run_allocator(st, &fixed, &inputs, |request, slots, types| {
                    allocate_global(request, slots, types, MAX_GLOBAL_SPILL_ROUNDS)
                })
            }
            .map_err(|message| CompileError::new("regalloc", &func.name, message))?;
            (regs, inputs)
        }
    };

    check_allocation(st, &fixed, &inputs, &regs);
    Ok(Allocated {
        regs,
        param_vregs: fixed.param_vregs,
        latency_bound,
    })
}

/// Hands one allocator the function as it stands.
fn run_allocator(
    st: &mut FnState,
    fixed: &FixedInputs,
    inputs: &ScheduleInputs,
    allocator: impl FnOnce(
        &AllocRequest,
        &mut SlotAllocator,
        &mut BTreeMap<VReg, Type>,
    ) -> Result<Allocation, String>,
) -> Result<Allocation, String> {
    let request = AllocRequest {
        func_name: &st.func.name,
        schedules: &st.schedules,
        cfg_succs: &fixed.cfg_succs,
        param_vregs: &fixed.param_vregs,
        arg_locs: &st.arg_locs,
        call_arg_precolors: &fixed.call_arg_precolors,
        call_args: &fixed.call_args,
        block_params: &inputs.block_params,
        copy_pairs: &inputs.copy_pairs,
        loop_depths: &fixed.loop_depths,
        registers: RegisterFile {
            frame_pointer: st.frame_pointer,
            sse: st.opts.sse,
            conv: st.func.conv,
        },
    };
    allocator(&request, &mut st.slots, &mut st.vreg_types)
}

/// Splits live ranges until the function colours without the allocator spilling,
/// and returns that colouring. Returns `None` when the splitter runs out of
/// rounds first, which leaves the rest to the allocator's own spill loop.
///
/// The colouring ends the loop, not an empty plan. A round lowers pressure where
/// it looked and its reloads are live somewhere themselves, so the splitter
/// finds more to do for as long as it is asked. The allocator's spill loop is the
/// last resort because the splitter places a value better.
///
/// Round 0 does not colour first. If it has something to split, pressure exceeds
/// the budget and the colouring cannot fit.
fn split_until_it_colours(
    st: &mut FnState,
    fixed: &mut FixedInputs,
) -> Option<(Allocation, ScheduleInputs)> {
    let dom = {
        let rpo = cfg::compute_rpo(st.func);
        DomOrder::new(&cfg::compute_idom(st.func, &rpo))
    };
    let mut phi_uses = terminator_uses(&st.schedules);
    // Counting the values live across a call finds the largest clique, and
    // coalescing and the ABI's fixed registers can make the colouring need one
    // register more than that. The splitter then holds one back: the allocator's
    // own spilling cannot take a block parameter, which is usually in the way.
    let mut call_crossing_reserve = 0;
    let mut relieved = 0;
    let stack_args: VRegBitSet = fixed.call_args.on_stack.iter().copied().collect();
    for round in 0..MAX_SPLIT_ROUNDS {
        let liveness = compute_global_liveness(&st.schedules, &fixed.cfg_succs, &phi_uses);
        let hopeless = || cannot_colour(&st.schedules, &liveness, &stack_args, st.frame_pointer);
        if round > 0 && !hopeless() {
            let inputs = ScheduleInputs::of(st);
            let probe = run_allocator(st, fixed, &inputs, |request, slots, types| {
                allocate_global(request, slots, types, 0)
            });
            if let Ok(regs) = probe {
                return Some((regs, inputs));
            }
        }

        let points = points_in_round(relieved);
        relieved += points;
        let request = SplitRequest {
            func: st.func,
            dom: &dom,
            egraph: st.egraph,
            extraction: st.extraction,
            cost_model: &st.cost_model,
            block_param_map: st.block_param_map,
            arg_locs: &st.arg_locs,
            loop_depths: &fixed.loop_depths,
            schedules: &st.schedules,
            class_to_vreg: &st.class_to_vreg,
            liveness: &liveness,
            gpr_budget: planned_colors(RegClass::GPR, st.frame_pointer),
            xmm_budget: planned_colors(RegClass::XMM, st.frame_pointer),
            stack_args: &stack_args,
            points,
            call_crossing_reserve,
            slot_params: &st.slot_params,
        };
        let plan = plan_splits(&request, st.next_vreg, &mut st.slots, &mut st.vreg_types);
        let converged = plan.is_empty();
        apply_plan(st, plan, &mut fixed.call_arg_precolors);
        store_slot_routed_arguments(st, &dom);
        phi_uses = terminator_uses(&st.schedules);

        // An empty plan in round 0 has not been checked against the colouring.
        if converged && round > 0 {
            if call_crossing_reserve > 0 {
                break;
            }
            call_crossing_reserve = 1;
        }
    }
    None
}

/// Commits one round's plan to the schedules, and moves each call argument's
/// ABI register to the reload that now carries it.
fn apply_plan(st: &mut FnState, plan: SplitPlan, call_arg_precolors: &mut [(VReg, Reg)]) {
    st.slot_params.extend(plan.slot_params.clone());

    let call_args: BTreeSet<VReg> = call_arg_precolors.iter().map(|&(v, _)| v).collect();
    // The first rewrite of a VReg is the one at its call. Later ones are reloads
    // for other uses, which must not inherit the ABI register.
    let mut reload_of: BTreeMap<VReg, VReg> = BTreeMap::new();
    for rewrite in &plan.rewrites {
        let old = st.schedules[rewrite.block][rewrite.inst].operands[rewrite.operand];
        if call_args.contains(&old) {
            reload_of.entry(old).or_insert(rewrite.to);
        }
    }

    apply_plan_to(
        &mut st.schedules,
        &mut st.class_to_vreg,
        &mut st.next_vreg,
        plan,
    );
    for (vreg, _) in call_arg_precolors {
        if let Some(&reload) = reload_of.get(vreg) {
            *vreg = reload;
        }
    }

    if trace::enabled_for("split", &st.func.name) {
        for (block_idx, sched) in st.schedules.iter().enumerate() {
            tracing::debug!(
                target: "blitz::split",
                "[{}] block {block_idx} after split plan:\n{}",
                st.func.name,
                trace::format_schedule(sched, None),
            );
        }
    }
}

/// A terminator argument whose destination parameter lives in a slot.
struct RoutedArg {
    arg_idx: u32,
    vreg: VReg,
    dest: (BlockId, u32),
    info: SlotSpilledParamInfo,
}

/// Turns each terminator argument bound for a slot into a store of its own.
///
/// The terminator's operands are one parallel copy, which needs every argument
/// readable at one point, so sixteen slot-bound arguments left there still ask
/// for sixteen registers at once. A store clobbers no other argument's register,
/// so these go one at a time.
///
/// Decided per argument, by the destination it feeds. An edge can pass one
/// routed parameter's VReg to a different parameter. `edge_copies` reads an
/// argument index with no operand as one whose store is already in the block.
fn store_slot_routed_arguments(st: &mut FnState, dom: &DomOrder) {
    for (block_idx, block) in st.func.blocks.iter().enumerate() {
        let terminator = block.ops.last().expect("block must have terminator");
        let dests = terminator_arg_destinations(terminator);
        let routed: Vec<RoutedArg> = terminator_arg_operands(&st.schedules[block_idx])
            .into_iter()
            .filter_map(|(arg_idx, vreg)| {
                let &dest = dests.get(arg_idx as usize)?;
                let info = st.slot_params.get(&dest)?.clone();
                Some(RoutedArg {
                    arg_idx,
                    vreg,
                    dest,
                    info,
                })
            })
            .collect();
        if routed.is_empty() {
            continue;
        }
        let args: BTreeSet<u32> = routed.iter().map(|arg| arg.arg_idx).collect();
        remove_terminator_arg_operands(&mut st.schedules[block_idx], &args);

        let arg_classes = terminator_arg_classes(terminator);
        let mut stores: Vec<(usize, ScheduledInst)> = Vec::new();
        for arg in &routed {
            if slot_already_filled(st, dom, block_idx, arg, &arg_classes) {
                continue;
            }
            let store = ScheduledInst {
                op: Op::Pseudo(PseudoOp::spill_store(arg.info.slot, arg.info.reg_class)),
                dst: st.fresh_vreg(),
                operands: vec![arg.vreg],
                line: Line::NONE,
            };
            let at = last_needed(&st.schedules[block_idx], arg.vreg, arg.info.slot);
            stores.push((at, store));
        }
        // Descending, so an insertion never moves a position not yet used.
        stores.sort_by_key(|&(at, _)| Reverse(at));
        for (at, store) in stores {
            st.schedules[block_idx].insert(at, store);
        }
    }
}

/// Whether the slot holds the argument's value without a store: the edge is a
/// back edge and the argument is the parameter itself, which the forward edge
/// into the loop stored.
///
/// Both halves are needed. On a forward edge an argument equal to its parameter
/// is the value arriving for the first time. The class says whether it is the
/// parameter, since two values can share a VReg.
fn slot_already_filled(
    st: &FnState,
    dom: &DomOrder,
    block_idx: usize,
    arg: &RoutedArg,
    arg_classes: &[ClassId],
) -> bool {
    let (dest_block, param_idx) = arg.dest;
    let dest_idx = cfg::block_index(st.func, dest_block);
    if !dom.dominates(dest_idx, block_idx) {
        return false;
    }
    let same_class = arg_classes
        .get(arg.arg_idx as usize)
        .zip(st.block_param_map.get(&arg.dest))
        .is_some_and(|(&arg_class, &param_class)| {
            let uf = &st.egraph.unionfind;
            uf.find_immutable(arg_class) == uf.find_immutable(param_class)
        });
    same_class
        || arg.vreg == arg.info.vreg
        || st.func.blocks[dest_idx].param_vreg(param_idx) == Some(arg.vreg)
}

/// The first position in `sched` where `vreg` can be stored into `slot`.
///
/// Right after the value's definition or last other use, so that its register is
/// free from there on. Not before a reload of the same slot, which reads this
/// iteration's parameter while the store carries the next one's. And not between
/// a division and the projections that take its results out of RAX and RDX.
fn last_needed(sched: &[ScheduledInst], vreg: VReg, slot: i64) -> usize {
    let holds_back = |inst: &ScheduledInst| match inst.op {
        Op::Pseudo(PseudoOp::TerminatorArgs(_)) => false,
        Op::Pseudo(PseudoOp::SpillLoad(s) | PseudoOp::XmmSpillLoad(s)) if s == slot => true,
        _ => inst.dst == vreg || inst.operands.contains(&vreg),
    };
    let mut at = sched.iter().rposition(holds_back).map_or(0, |i| i + 1);
    while sched
        .get(at)
        .is_some_and(|inst| matches!(inst.op, Op::Pure(PureOp::Proj0 | PureOp::Proj1)))
    {
        at += 1;
    }
    at
}

/// Checks the allocation against the VRegs it was made for, which the rewrite to
/// machine registers erases.
fn check_allocation(st: &FnState, fixed: &FixedInputs, inputs: &ScheduleInputs, regs: &Allocation) {
    let name = &st.func.name;
    // A spill op naming a slot nobody allocated addresses a frame cell the
    // prologue does not reserve, or one another value owns. The displacement is
    // well-formed, so nothing downstream can tell.
    if cfg!(debug_assertions) {
        for inst in regs.per_block_insts.iter().flatten() {
            if let Some(slot) = inst.op.spill_slot() {
                assert!(
                    st.slots.owner(slot as u32).is_some(),
                    "[{name}] {inst:?} names slot {slot}, outside the {} this function allocated",
                    st.slots.count(),
                );
            }
        }
    }

    if trace::enabled_for("regalloc", name) {
        tracing::debug!(
            target: "blitz::regalloc",
            "[{name}] final assignment ({} vregs, {} spill slots):\n{}",
            regs.assignment.len(),
            st.slots.count(),
            trace::format_assignment(&regs.assignment),
        );
    }

    // Two VRegs live at once must not share a register. Liveness is recomputed
    // from the schedules as emitted, since the allocator's own graph would agree
    // with its own mistake.
    if verify::is_enabled() && st.func.blocks.len() > 1 {
        let errors = verify::verify_register_sharing(
            &regs.per_block_insts,
            &inputs.block_params,
            &fixed.cfg_succs,
            &regs.assignment,
            &regs.coalesce_aliases,
            &inputs.copy_pairs,
        );
        assert!(
            errors.is_empty(),
            "BLITZ_VERIFY: {} register-sharing violation(s) in function '{name}' after \
             register allocation:\n  - {}",
            errors.len(),
            errors.join("\n  - ")
        );
    }
}
