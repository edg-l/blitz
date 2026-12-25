use crate::ir::call_conv::CallConv;
use crate::ir::source::Line;
use crate::test_utils::ret;
use smallvec::smallvec;

use super::victims::{SplitKind, choose_split_kind, split_across_blocks, split_in_block};
use super::*;
use crate::compile::cfg::{compute_idom, compute_rpo};
use crate::compile::program_point::ProgramPoint;
use crate::egraph::enode::ENode;
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::BasicBlock;
use crate::ir::op::{MachOp, PseudoOp, PureOp};
use crate::regalloc::interference::VRegSet;
use crate::regalloc::spill::is_rematerializable;

fn inst(dst: u32, op: Op, operands: &[u32]) -> ScheduledInst {
    ScheduledInst {
        op,
        dst: VReg(dst),
        operands: operands.iter().copied().map(VReg).collect(),
        line: Line::NONE,
    }
}

fn iconst_op(value: i64) -> Op {
    Op::Pure(PureOp::Iconst(value, Type::I64))
}

fn iconst(dst: u32, value: i64) -> ScheduledInst {
    inst(dst, iconst_op(value), &[])
}

fn fconst(dst: u32, value: f64) -> ScheduledInst {
    inst(
        dst,
        Op::Pure(PureOp::Fconst(value.to_bits(), Type::F64)),
        &[],
    )
}

fn add(dst: u32, a: u32, b: u32) -> ScheduledInst {
    inst(dst, Op::Mach(MachOp::X86Add), &[a, b])
}

fn addsd(dst: u32, a: u32, b: u32) -> ScheduledInst {
    inst(dst, Op::Mach(MachOp::X86Addsd), &[a, b])
}

fn proj0(dst: u32, pair: u32) -> ScheduledInst {
    inst(dst, Op::Pure(PureOp::Proj0), &[pair])
}

fn float_call(dst: u32, args: &[u32]) -> ScheduledInst {
    inst(
        dst,
        Op::Pseudo(PseudoOp::CallResult(0, Type::F64, CallConv::SysV)),
        args,
    )
}

fn void_call(dst: u32, args: &[u32]) -> ScheduledInst {
    inst(
        dst,
        Op::Pseudo(PseudoOp::VoidCallBarrier(CallConv::SysV)),
        args,
    )
}

/// Everything a [`SplitRequest`] borrows, for a function whose blocks hold only
/// their terminators.
struct Fixture {
    func: Function,
    egraph: EGraph,
    class_to_vreg: ClassVRegMap,
    liveness: GlobalLiveness,
    schedules: Vec<Vec<ScheduledInst>>,
    slots: SlotAllocator,
}

/// The first VReg a plan may take. Higher than any a schedule here names.
const NEXT_VREG: u32 = 200;

impl Fixture {
    /// Blocks that run one after another, with nothing live between them.
    fn new(schedules: Vec<Vec<ScheduledInst>>) -> Self {
        let last = schedules.len() - 1;
        let blocks = (0..=last).map(|i| {
            let next = (i < last).then_some(i as BlockId + 1);
            (vec![], next)
        });
        Self::with_blocks(blocks.collect(), schedules)
    }

    /// Blocks with the given parameter types, each jumping to the given block or
    /// returning. A jump passes class 0 to every parameter.
    fn with_blocks(
        blocks: Vec<(Vec<Type>, Option<BlockId>)>,
        schedules: Vec<Vec<ScheduledInst>>,
    ) -> Self {
        let mut func = Function::new("test", vec![], vec![]);
        for (params, target) in &blocks {
            let id = func.fresh_block_id();
            let mut block = BasicBlock::new(id, params.clone());
            block.ops.push(match *target {
                Some(target) => {
                    let args = blocks[target as usize].0.iter().map(|_| ClassId(0));
                    EffectfulOp::Jump {
                        target,
                        args: TermArgs::classes(args.collect::<Vec<_>>()),
                    }
                }
                None => ret(),
            });
            func.blocks.push(block);
        }
        let n = schedules.len();
        Fixture {
            func,
            egraph: EGraph::new(),
            class_to_vreg: ClassVRegMap::new(),
            liveness: GlobalLiveness {
                live_in: vec![VRegSet::new(); n],
                live_out: vec![VRegSet::new(); n],
            },
            schedules,
            slots: SlotAllocator::new(),
        }
    }

    fn class_of(&mut self, op: Op) -> ClassId {
        self.egraph.add(ENode {
            op,
            children: smallvec![],
        })
    }

    /// Runs `body` on this function with budgets of 15 GPRs and 16 XMM registers.
    fn with_request<R>(&mut self, body: impl FnOnce(&SplitRequest, &mut SlotAllocator) -> R) -> R {
        let dom = DomOrder::new(&compute_idom(&self.func, &compute_rpo(&self.func)));
        let request = SplitRequest {
            func: &self.func,
            dom: &dom,
            egraph: &self.egraph,
            extraction: &ExtractionResult {
                choices: BTreeMap::new(),
            },
            cost_model: &CostModel::new(),
            block_param_map: &self.egraph.block_param_classes(),
            arg_locs: &[],
            loop_depths: &BTreeMap::new(),
            schedules: &self.schedules,
            class_to_vreg: &self.class_to_vreg,
            liveness: &self.liveness,
            gpr_budget: 15,
            xmm_budget: 16,
            frame_pointer: false,
            stack_args: &VRegBitSet::default(),
            points: 1,
            call_crossing_reserve: 0,
            slot_params: &BlockParamSlotMap::new(),
        };
        body(&request, &mut self.slots)
    }

    fn plan(&mut self) -> SplitPlan {
        self.with_request(|request, slots| {
            plan_splits(request, NEXT_VREG, slots, &mut BTreeMap::new())
        })
    }

    /// The plan one split makes.
    fn split(&mut self, split: impl FnOnce(&Round, &mut PlanBuilder)) -> SplitPlan {
        self.with_request(|request, slots| {
            let round = Round::new(request, NEXT_VREG);
            let mut types = BTreeMap::new();
            let mut plan = PlanBuilder::new(request.schedules.len(), NEXT_VREG, slots, &mut types);
            split(&round, &mut plan);
            plan.finish()
        })
    }

    fn split_across_blocks(&mut self, victim: u32, class: RegClass) -> SplitPlan {
        self.split(|round, plan| split_across_blocks(round, VReg(victim), class, plan))
    }

    fn split_in_block(&mut self, victim: u32, class: RegClass, kind: SplitKind) -> SplitPlan {
        self.split(|round, plan| {
            let scan = BlockScan::new(round, 0);
            split_in_block(round, &scan, VReg(victim), class, kind, plan);
        })
    }

    fn kind_for(&mut self, victim: u32, class: Option<ClassId>, call_args: &[u32]) -> SplitKind {
        self.with_request(|request, _| {
            choose_split_kind(
                &Round::new(request, NEXT_VREG),
                VReg(victim),
                class,
                &call_args.iter().copied().map(VReg).collect(),
                &BTreeSet::new(),
            )
        })
    }

    /// The schedules with `plan` applied.
    fn apply(&mut self, plan: SplitPlan) -> &[Vec<ScheduledInst>] {
        let mut next_vreg = NEXT_VREG;
        apply_plan_to(
            &mut self.schedules,
            &mut self.class_to_vreg,
            &mut next_vreg,
            plan,
        );
        &self.schedules
    }
}

/// The pseudo-ops of `schedule` that name a slot, in order.
fn spill_traffic(schedule: &[ScheduledInst]) -> Vec<&Op> {
    schedule
        .iter()
        .map(|inst| &inst.op)
        .filter(|op| op.spill_slot().is_some())
        .collect()
}

fn inserted(plan: &SplitPlan, block: usize) -> Vec<&Op> {
    plan.insertions[block].iter().map(|(_, i)| &i.op).collect()
}

const STORE: Op = Op::Pseudo(PseudoOp::SpillStore(0));
const LOAD: Op = Op::Pseudo(PseudoOp::SpillLoad(0));
const XMM_STORE: Op = Op::Pseudo(PseudoOp::XmmSpillStore(0));
const XMM_LOAD: Op = Op::Pseudo(PseudoOp::XmmSpillLoad(0));

#[test]
fn nothing_is_split_under_budget() {
    let mut f = Fixture::new(vec![vec![fconst(0, 1.0), fconst(1, 2.0), addsd(2, 0, 1)]]);
    assert!(f.plan().is_empty());
}

/// Seventeen constants from `first` on, all live at once, and their sum.
fn seventeen_at_once(first: u32) -> Vec<ScheduledInst> {
    let values = (0..17).map(|i| iconst(first + i, i64::from(i)));
    let sums = (1..17).map(|i| {
        let sum = if i == 1 { first } else { first + 15 + i };
        add(first + 16 + i, sum, first + i)
    });
    values.chain(sums).collect()
}

#[test]
fn a_round_relieves_every_point_that_is_sure_to_need_it() {
    let mut schedule = seventeen_at_once(0);
    schedule.extend(seventeen_at_once(100));
    let plan = Fixture::new(vec![schedule]).plan();
    let stored: Vec<u32> = plan.insertions[0]
        .iter()
        .filter(|(_, inst)| matches!(inst.op, Op::Pseudo(PseudoOp::SpillStore(_))))
        .map(|(_, inst)| inst.operands[0].0)
        .collect();
    assert!(stored.iter().any(|&v| v < 100), "first run: {stored:?}");
    assert!(stored.iter().any(|&v| v >= 100), "second run: {stored:?}");
}

#[test]
fn more_live_values_than_registers_cannot_be_coloured() {
    let coloured = |values: u32| {
        let mut schedule: Vec<_> = (0..values).map(|i| iconst(i, 0)).collect();
        schedule.push(void_call(values, &(0..values).collect::<Vec<_>>()));
        let f = Fixture::new(vec![schedule]);
        !cannot_colour(&f.schedules, &f.liveness, &VRegBitSet::default(), false)
    };
    assert!(coloured(14));
    assert!(!coloured(15));
}

#[test]
fn xmm_values_across_a_call_are_split() {
    let mut schedule: Vec<ScheduledInst> = (0..17).map(|v| fconst(v, v as f64)).collect();
    schedule.push(float_call(17, &[]));
    schedule.extend((0..17).map(|v| addsd(18 + v, v, 17)));
    let mut f = Fixture::new(vec![schedule]);
    assert!(!f.plan().rewrites.is_empty());
}

// ── How a victim leaves ──────────────────────────────────────────────────────

/// A value that only a slot can bring back.
fn loaded(dst: u32) -> ScheduledInst {
    let load = PseudoOp::LoadResult(dst, Type::I64);
    inst(dst, Op::Pseudo(load), &[])
}

/// Two blocks with a call each, and `n` values from the first live to the end of the second.
/// The second reads `reads` before its call.
fn across_two_calls(n: u32, reads: &[u32]) -> Fixture {
    let mut first: Vec<ScheduledInst> = (0..n).map(loaded).collect();
    first.push(void_call(100, &[]));
    let mut second: Vec<ScheduledInst> =
        (110..).zip(reads).map(|(dst, &v)| add(dst, v, v)).collect();
    second.push(void_call(101, &[]));
    let mut f = Fixture::new(vec![first, second]);
    let all = || (0..n as usize).collect::<VRegSet>();
    f.liveness.live_out = vec![all(), all()];
    f.liveness.live_in[1] = all();
    f
}

/// The values a plan stores to slots.
fn stored(plan: &SplitPlan) -> Vec<VReg> {
    let insts = plan.insertions.iter().flatten().map(|(_, inst)| inst);
    insts
        .filter(|inst| matches!(inst.op, Op::Pseudo(PseudoOp::SpillStore(_))))
        .map(|inst| inst.operands[0])
        .collect()
}

#[test]
fn a_value_moved_for_one_call_is_not_made_up_for_at_the_next() {
    // Six registers survive a call here with a budget of 15.
    let plan = across_two_calls(9, &[]).plan();
    assert_eq!(stored(&plan).len(), 2);
}

#[test]
fn the_values_read_least_leave_at_a_call() {
    let plan = across_two_calls(9, &[0, 1, 2, 3, 4, 5, 6]).plan();
    assert_eq!(stored(&plan), [VReg(7), VReg(8)]);
}

#[test]
fn a_value_that_recomputes_from_nothing_is_rematerialized() {
    let ops = [
        iconst_op(42),
        Op::Pure(PureOp::Fconst(2.5f64.to_bits(), Type::F64)),
        Op::Pseudo(PseudoOp::StackAddr(5)),
    ];
    for op in ops {
        assert!(is_rematerializable(&inst(0, op.clone(), &[])));
        let mut f = Fixture::new(vec![vec![]]);
        let class = f.class_of(op.clone());
        let kind = f.kind_for(0, Some(class), &[]);
        assert!(
            matches!(&kind, SplitKind::Remat(chosen) if *chosen == op),
            "{op:?}: {kind:?}"
        );
    }
}

#[test]
fn a_value_of_no_known_class_goes_to_a_slot() {
    let kind = Fixture::new(vec![vec![]]).kind_for(0, None, &[]);
    assert!(matches!(kind, SplitKind::SlotSpill), "{kind:?}");
}

/// The call finds its argument in the VReg it names.
#[test]
fn a_call_argument_is_never_rematerialized() {
    let mut f = Fixture::new(vec![vec![iconst(0, 42), void_call(1, &[0]), proj0(2, 0)]]);
    let class = f.class_of(iconst_op(42));
    let kind = f.kind_for(0, Some(class), &[0]);
    assert!(matches!(kind, SplitKind::SlotSpill), "{kind:?}");

    let plan = f.split_in_block(0, RegClass::GPR, kind);
    assert_eq!(inserted(&plan, 0), [&STORE, &LOAD, &LOAD]);
}

// ── Splits in one block ──────────────────────────────────────────────────────

#[test]
fn remat_emits_one_copy_per_use() {
    let mut f = Fixture::new(vec![vec![iconst(0, 99), proj0(1, 0), proj0(2, 0)]]);
    let plan = f.split_in_block(0, RegClass::GPR, SplitKind::Remat(iconst_op(99)));
    assert_eq!(inserted(&plan, 0), [&iconst_op(99), &iconst_op(99)]);
    assert_eq!(plan.rewrites.len(), 2);
    assert_eq!(f.slots.count(), 0, "recomputing needs no slot");
}

#[test]
fn an_xmm_victim_uses_xmm_moves() {
    let mut f = Fixture::new(vec![vec![fconst(0, 1.0), addsd(1, 0, 0)]]);
    let plan = f.split_in_block(0, RegClass::XMM, SplitKind::SlotSpill);
    assert_eq!(inserted(&plan, 0), [&XMM_STORE, &XMM_LOAD]);
}

/// A projection takes its value out of a register the pair still owns.
#[test]
fn a_store_goes_after_the_projections_of_its_value() {
    let mut f = Fixture::new(vec![vec![
        iconst(0, 1),
        add(1, 0, 0),
        proj0(2, 1),
        add(3, 1, 0),
    ]]);
    let plan = f.split_in_block(1, RegClass::GPR, SplitKind::SlotSpill);
    assert!(
        matches!(&plan.insertions[0][0], (3, store) if store.op == STORE),
        "the store follows the projection"
    );
}

// ── Splits across blocks ─────────────────────────────────────────────────────

#[test]
fn a_value_is_stored_once_and_reloaded_where_it_is_used() {
    let mut f = Fixture::new(vec![
        vec![iconst(1, 0), iconst(2, 0), add(0, 1, 2)],
        vec![proj0(3, 0)],
        vec![iconst(4, 2)],
        vec![proj0(5, 0)],
    ]);
    let plan = f.split_across_blocks(0, RegClass::GPR);
    assert_eq!(f.slots.count(), 1);
    let schedules = f.apply(plan);

    assert_eq!(spill_traffic(&schedules[0]), [&STORE]);
    assert_eq!(schedules[0][3].op, STORE, "after the definition");
    assert!(spill_traffic(&schedules[2]).is_empty(), "no use, no reload");
    for block in [1, 3] {
        assert_eq!(schedules[block][0].op, LOAD);
        assert_eq!(schedules[block][1].operands, [schedules[block][0].dst]);
    }
}

#[test]
fn a_constant_used_in_another_block_is_rematerialized() {
    let mut f = Fixture::new(vec![vec![iconst(5, 1)], vec![proj0(1, 5)]]);
    let plan = f.split_across_blocks(5, RegClass::GPR);
    assert_eq!(f.slots.count(), 0);
    assert!(plan.insertions[0].is_empty(), "nothing is stored");
    assert_eq!(inserted(&plan, 1), [&iconst_op(1)]);
}

#[test]
#[should_panic(expected = "no instruction defines it")]
fn a_value_nothing_defines_cannot_be_stored() {
    Fixture::new(vec![vec![proj0(1, 0)]]).split_across_blocks(0, RegClass::GPR);
}

// ── Block parameters ─────────────────────────────────────────────────────────

/// `predecessors` blocks that all jump to one with an `F64` parameter, VReg 0,
/// which is live into it. The last block holds `schedule`.
fn param_fixture(predecessors: usize, schedule: Vec<ScheduledInst>) -> Fixture {
    let last = predecessors;
    let mut blocks = vec![(vec![], Some(last as BlockId)); predecessors];
    blocks.push((vec![Type::F64], None));
    let mut schedules = vec![vec![]; predecessors];
    schedules.push(schedule);

    let mut f = Fixture::with_blocks(blocks, schedules);
    let param = Op::Pure(PureOp::BlockParam(last as BlockId, 0, Type::F64));
    let class = f.class_of(param);
    f.class_to_vreg.insert_full_range(class, VReg(0));
    f.liveness.live_in[last].insert(0);
    f
}

fn route(f: &mut Fixture) -> SplitPlan {
    f.split(|round, plan| {
        params::route_xmm_live_at_calls(round, plan);
        params::route_to_slots(round, plan);
    })
}

#[test]
fn an_xmm_parameter_read_after_a_call_gets_a_slot() {
    let mut f = param_fixture(1, vec![float_call(1, &[]), addsd(2, 0, 1)]);
    let plan = route(&mut f);
    let info = &plan.slot_params[&(1, 0)];
    assert_eq!((info.vreg, info.slot), (VReg(0), 0));
    assert_eq!(info.reg_class, RegClass::XMM);

    f.apply(plan);
    let class = f.egraph.block_param_classes()[&(1, 0)];
    let at_entry = f.class_to_vreg.lookup(class, ProgramPoint::block_entry(1));
    assert_eq!(at_entry, None, "no register holds it at the entry");
}

#[test]
fn an_xmm_parameter_a_call_reads_last_keeps_its_register() {
    let mut f = param_fixture(1, vec![addsd(1, 0, 0), float_call(2, &[0, 1])]);
    assert!(route(&mut f).is_empty());
}

/// It holds its register from the block's entry, so a call ahead of the marker takes it.
#[test]
fn an_xmm_parameter_whose_marker_follows_a_call_gets_a_slot() {
    let param = Op::Pure(PureOp::BlockParam(1, 0, Type::F64));
    let mut f = param_fixture(1, vec![float_call(1, &[]), inst(0, param, &[])]);
    assert_eq!(route(&mut f).slot_params[&(1, 0)].vreg, VReg(0));
}

#[test]
fn a_parameter_the_plan_moved_already_gets_no_second_slot() {
    let mut f = param_fixture(1, vec![float_call(1, &[]), addsd(2, 0, 1)]);
    let plan = f.split(|round, plan| {
        plan.claim(VReg(0));
        params::route_xmm_live_at_calls(round, plan);
        params::route_to_slots(round, plan);
    });
    assert!(plan.is_empty());
}

#[test]
fn a_parameter_is_reloaded_before_each_use_a_call_separates() {
    let mut f = param_fixture(1, vec![float_call(1, &[0]), addsd(2, 0, 1)]);
    let plan = route(&mut f);
    assert_eq!(inserted(&plan, 1), [&XMM_LOAD, &XMM_LOAD]);
    assert_eq!(plan.rewrites.len(), 2);
}

#[test]
fn consecutive_uses_of_a_parameter_share_a_reload() {
    let mut f = param_fixture(1, vec![float_call(1, &[]), addsd(2, 0, 0), addsd(3, 0, 2)]);
    let plan = route(&mut f);
    assert_eq!(inserted(&plan, 1), [&XMM_LOAD]);
    assert_eq!(plan.rewrites.len(), 3);
}

#[test]
fn every_predecessor_of_a_parameter_shares_its_slot() {
    let mut f = param_fixture(2, vec![float_call(1, &[]), addsd(2, 0, 1)]);
    let plan = route(&mut f);
    assert_eq!(f.slots.count(), 1);
    assert_eq!(plan.slot_params[&(2, 0)].slot, 0);
}

// ── Applying a plan ──────────────────────────────────────────────────────────

/// A reload's segment is where it stands after every insertion, so an insertion
/// ahead of it moves the segment too.
#[test]
fn segments_are_in_final_coordinates() {
    let mut f = Fixture::new(vec![vec![iconst(0, 1), iconst(1, 2), proj0(2, 0)]]);
    let class = f.class_of(iconst_op(1));
    let plan = f.split(|round, plan| {
        plan.store(0, 1, VReg(0), PseudoOp::SpillStore(0));
        plan.reload_runs(
            VReg(0),
            Some(class),
            &LOAD,
            (0, &round.req.schedules[0]),
            round.uses(VReg(0)),
        );
    });
    let schedule = &f.apply(plan)[0];
    assert_eq!((&schedule[1].op, &schedule[3].op), (&STORE, &LOAD));
    let reload = schedule[3].dst;
    assert_eq!(schedule[4].operands, [reload]);
    let at = |inst| {
        let point = ProgramPoint::inst_point(0, inst);
        f.class_to_vreg.lookup(class, point)
    };
    assert_eq!((at(2), at(3), at(4)), (None, Some(reload), Some(reload)));
}

/// One load serves consecutive readers, and a gap between two of them ends its range.
#[test]
fn consecutive_uses_share_a_load() {
    let uses = vec![
        iconst(0, 1),
        proj0(1, 0),
        proj0(2, 0),
        iconst(3, 2),
        proj0(4, 0),
    ];
    let mut f = Fixture::new(vec![uses]);
    let plan = f.split(|round, plan| {
        plan.reload_runs(
            VReg(0),
            None,
            &LOAD,
            (0, &round.req.schedules[0]),
            round.uses(VReg(0)),
        );
    });
    assert_eq!(spill_traffic(&f.apply(plan)[0]), [&LOAD, &LOAD]);
}

/// A reload may read the slot the store at the same point fills.
#[test]
fn a_store_goes_before_a_load_at_the_same_point() {
    let mut f = Fixture::new(vec![vec![iconst(0, 1), proj0(1, 0)]]);
    let plan = f.split(|round, plan| {
        plan.reload_runs(
            VReg(0),
            None,
            &LOAD,
            (0, &round.req.schedules[0]),
            round.uses(VReg(0)),
        );
        plan.store(0, 1, VReg(0), PseudoOp::SpillStore(0));
    });
    assert_eq!(spill_traffic(&f.apply(plan)[0]), [&STORE, &LOAD]);
}

#[test]
fn a_value_the_overfull_instruction_reads_stays() {
    // Sixteen values are live at the addition, one more than there are registers. The two it
    // reads have been live the longest and would have to be reloaded for it.
    let early = [iconst(0, 1), iconst(1, 2)];
    let unused = (100..110).map(|v| iconst(v, 3));
    let others: Vec<u32> = (2..16).collect();
    let mut schedule: Vec<ScheduledInst> = early.into_iter().chain(unused).collect();
    schedule.extend(others.iter().map(|&v| iconst(v, 4)));
    let addition = schedule.len();
    schedule.extend([add(20, 0, 1), proj0(21, 20), void_call(22, &others)]);
    let plan = Fixture::new(vec![schedule]).plan();
    let rewrites = &plan.rewrites;
    assert!(!rewrites.is_empty());
    assert!(rewrites.iter().all(|r| r.inst != addition), "{rewrites:?}");
}
