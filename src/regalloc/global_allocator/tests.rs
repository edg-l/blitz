use crate::ir::call_conv::CallConv;
use crate::ir::source::Line;
use std::sync::LazyLock;

use super::report::{most_common_definitions, op_kind};
use super::*;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};
use crate::regalloc::CallArgVRegs;
use crate::regalloc::coloring::RegisterFile;
use crate::x86::reg::RegClass;

const REGISTERS: RegisterFile = RegisterFile {
    frame_pointer: false,
    sse: true,
    conv: CallConv::SysV,
};

fn inst(dst: u32, op: Op, operands: &[u32]) -> ScheduledInst {
    ScheduledInst {
        op,
        dst: VReg(dst),
        operands: operands.iter().copied().map(VReg).collect(),
        line: Line::NONE,
    }
}

fn iconst(dst: u32) -> ScheduledInst {
    inst(dst, Op::Pure(PureOp::Iconst(dst as i64, Type::I64)), &[])
}

fn read(dst: u32, src: u32) -> ScheduledInst {
    let widen = MachOp::X86Movzx {
        from: Type::I8,
        to: Type::I64,
    };
    inst(dst, Op::Mach(widen), &[src])
}

fn add(dst: u32, operands: &[u32]) -> ScheduledInst {
    inst(dst, Op::Mach(MachOp::X86Add), operands)
}

fn addsd(dst: u32, src: u32) -> ScheduledInst {
    inst(dst, Op::Mach(MachOp::X86Addsd), &[src, src])
}

fn void_call(dst: u32, args: &[u32]) -> ScheduledInst {
    inst(
        dst,
        Op::Pseudo(PseudoOp::VoidCallBarrier(CallConv::SysV)),
        args,
    )
}

/// What an [`AllocRequest`] borrows, with RBP allocatable and nothing pinned.
struct Fixture {
    schedules: Vec<Vec<ScheduledInst>>,
    cfg_succs: Vec<smallvec::SmallVec<[usize; 2]>>,
    block_params: Vec<VRegSet>,
    params: Vec<(VReg, Reg)>,
    call_pins: Vec<(VReg, Reg)>,
    copy_pairs: Vec<(VReg, VReg)>,
}

impl Fixture {
    fn new(schedules: Vec<Vec<ScheduledInst>>, cfg_succs: Vec<Vec<usize>>) -> Self {
        Fixture {
            block_params: vec![VRegSet::new(); schedules.len()],
            schedules,
            cfg_succs: cfg_succs.into_iter().map(Into::into).collect(),
            params: vec![],
            call_pins: vec![],
            copy_pairs: vec![],
        }
    }

    fn one_block(schedule: Vec<ScheduledInst>) -> Self {
        Self::new(vec![schedule], vec![vec![]])
    }

    fn request(&self) -> AllocRequest<'_> {
        static NO_CALL_ARGS: LazyLock<CallArgVRegs> = LazyLock::new(CallArgVRegs::default);
        static NO_LOOPS: BTreeMap<VReg, u32> = BTreeMap::new();
        AllocRequest {
            func_name: "test",
            schedules: &self.schedules,
            cfg_succs: &self.cfg_succs,
            terminator_reads: &[],
            calls_returning_twice: false,
            param_vregs: &self.params,
            arg_locs: &[],
            call_arg_precolors: &self.call_pins,
            call_args: &NO_CALL_ARGS,
            block_params: &self.block_params,
            copy_pairs: &self.copy_pairs,
            loop_depths: &NO_LOOPS,
            registers: REGISTERS,
        }
    }

    fn interference(&self) -> Interference {
        Interference::build(
            &self.request(),
            &self.schedules,
            &self.block_params,
            &VRegSet::new(),
        )
    }

    fn interfere(&self, a: usize, b: usize) -> bool {
        self.interference().graph.adj[a].contains(b)
    }

    /// The fixed colours, and the parameters that lost their pin.
    fn fixed_colours(&self) -> (BTreeMap<usize, u32>, Vec<(VReg, Reg)>) {
        let mut interference = self.interference();
        let phantoms = interference.add_clobber_phantoms(&self.schedules, REGISTERS);
        Pins::new(
            &self.request(),
            &self.schedules,
            &CoalesceAliases::default(),
        )
        .into_colours(&interference.graph, phantoms, REGISTERS)
    }

    fn colour(&self) -> Colouring {
        let graph = self.interference().graph;
        colour(&self.schedules, &graph, &BTreeMap::new(), REGISTERS)
    }

    fn allocate(&self, slots: &mut SlotAllocator) -> Allocation {
        allocate_global(
            &self.request(),
            slots,
            &mut BTreeMap::new(),
            MAX_GLOBAL_SPILL_ROUNDS,
        )
        .expect("the function allocates")
    }
}

fn reg_of(allocation: &Allocation, v: u32) -> Reg {
    let vreg = allocation.coalesce_aliases.resolve(VReg(v));
    let reg = allocation.reg(vreg);
    reg.unwrap_or_else(|| panic!("v{v} has no register"))
}

fn gpr_colour(reg: Reg) -> u32 {
    let order = REGISTERS.allocatable(RegClass::GPR);
    order.iter().position(|&r| r == reg).unwrap() as u32
}

// ── Reports ──────────────────────────────────────────────────────────────────

#[test]
fn op_kind_drops_the_payload() {
    let kind = |op| op_kind(&op);
    assert_eq!(kind(iconst(5).op), "Pure(Iconst)");
    assert_eq!(kind(Op::Mach(MachOp::X86Add)), "Mach(X86Add)");
    let param = Op::Pure(PureOp::BlockParam(0, 0, Type::I64));
    assert_eq!(kind(param), "Pure(BlockParam)");
}

#[test]
fn definitions_are_ranked_by_count() {
    let sched = vec![vec![
        iconst(0),
        iconst(1),
        add(2, &[0, 1]),
        add(3, &[0, 1]),
        add(4, &[0, 1]),
    ]];
    let vregs: Vec<VReg> = (0..5).map(VReg).collect();
    assert_eq!(
        most_common_definitions(&vregs, &sched),
        "Mach(X86Add)x3, Pure(Iconst)x2"
    );
    assert_eq!(most_common_definitions(&[], &[]), "nothing");
    assert_eq!(most_common_definitions(&[VReg(9)], &[]), "NoDefx1");
}

// ── The graph ────────────────────────────────────────────────────────────────

#[test]
fn values_of_different_blocks_do_not_interfere() {
    let f = Fixture::new(
        vec![vec![iconst(0), iconst(1)], vec![read(2, 0)]],
        vec![vec![1], vec![]],
    );
    assert!(f.interfere(0, 1), "v0 is live out past v1's definition");
    assert!(!f.interfere(1, 2));
}

#[test]
fn values_of_two_arms_do_not_interfere() {
    let f = Fixture::new(
        vec![
            vec![iconst(0)],
            vec![iconst(1)],
            vec![iconst(2)],
            vec![read(3, 0)],
        ],
        vec![vec![1, 2], vec![3], vec![3], vec![]],
    );
    assert!(!f.interfere(1, 2));
    assert!(f.interfere(0, 1), "v0 is live through both arms");
}

#[test]
fn a_value_live_into_a_loop_interferes_with_its_body() {
    let f = Fixture::new(
        vec![vec![iconst(0)], vec![iconst(2), add(1, &[0, 2])]],
        vec![vec![1], vec![0]],
    );
    assert!(f.interfere(0, 2));
}

#[test]
fn a_call_adds_phantoms_only_where_a_value_lives_across_it() {
    let phantoms = |f: &Fixture| {
        f.interference()
            .add_clobber_phantoms(&f.schedules, REGISTERS)
    };
    let across = Fixture::one_block(vec![iconst(0), void_call(1, &[]), read(2, 0)]);
    assert!(!phantoms(&across).is_empty());
    let argument = Fixture::one_block(vec![iconst(0), void_call(1, &[0])]);
    assert!(phantoms(&argument).is_empty(), "v0 dies at the call");
}

// ── Pins ─────────────────────────────────────────────────────────────────────

#[test]
fn a_parameter_live_across_a_call_loses_its_pin() {
    let mut f = Fixture::one_block(vec![iconst(0), void_call(1, &[]), read(2, 0)]);
    f.params = vec![(VReg(0), Reg::RDI)];
    let (colours, dropped) = f.fixed_colours();
    assert_eq!(dropped, [(VReg(0), Reg::RDI)]);
    assert!(!colours.contains_key(&0));
}

#[test]
fn a_call_pin_fixes_a_colour() {
    let mut f = Fixture::one_block(vec![iconst(0), iconst(1)]);
    f.call_pins = vec![(VReg(0), Reg::RDI), (VReg(1), Reg::RAX)];
    let (colours, _) = f.fixed_colours();
    assert_eq!(colours[&0], gpr_colour(Reg::RDI));
    assert_eq!(colours[&1], gpr_colour(Reg::RAX));
}

/// The request names VRegs as they were before coalescing, in every round.
#[test]
fn a_pin_follows_the_vreg_it_was_merged_into() {
    let mut f = Fixture::one_block(vec![iconst(3)]);
    f.params = vec![(VReg(0), Reg::RDI)];
    let aliases = CoalesceAliases::new(&[(3, 0)]);
    let pins = Pins::new(&f.request(), &f.schedules, &aliases);
    assert_eq!(pins.registers(), &BTreeMap::from([(3, Reg::RDI)]));
}

// ── Colouring ────────────────────────────────────────────────────────────────

/// `n` constants, all read by one instruction.
fn all_live_at_once(n: u32) -> Vec<ScheduledInst> {
    let mut sched: Vec<ScheduledInst> = (0..n).map(iconst).collect();
    sched.push(add(n, &(0..n).collect::<Vec<_>>()));
    sched
}

#[test]
fn a_function_under_budget_gives_every_vreg_a_register() {
    let f = Fixture::new(
        vec![
            vec![iconst(0), iconst(1), add(2, &[0, 1])],
            vec![read(3, 2)],
        ],
        vec![vec![1], vec![]],
    );
    let colouring = f.colour();
    assert!(colouring.fits());
    assert_eq!(colouring.registers.len(), 4);
}

#[test]
fn more_live_values_than_registers_overshoot() {
    let colouring = Fixture::one_block(all_live_at_once(16)).colour();
    assert_eq!(colouring.gpr_overshoot, 2);
    assert_eq!(colouring.over_budget.len(), 2);
    assert_eq!(colouring.conflict.len(), 16, "the whole clique");
}

// ── Allocation ───────────────────────────────────────────────────────────────

#[test]
fn values_beyond_the_caller_saved_registers_use_callee_saved_ones() {
    let f = Fixture::one_block(all_live_at_once(10));
    let allocation = f.allocate(&mut SlotAllocator::new());
    assert!(!allocation.callee_saved_used.is_empty());
}

#[test]
fn low_pressure_spills_nothing() {
    let f = Fixture::new(
        vec![
            vec![iconst(0), iconst(1), add(2, &[0, 1])],
            vec![read(3, 2)],
        ],
        vec![vec![1], vec![]],
    );
    let mut slots = SlotAllocator::new();
    let allocation = f.allocate(&mut slots);
    assert_eq!(slots.count(), 0);
    (0..4).for_each(|v| _ = reg_of(&allocation, v));
    let lengths: Vec<usize> = allocation.per_block_insts.iter().map(Vec::len).collect();
    assert_eq!(lengths, [3, 1]);
}

/// Twenty values live at once and read one at a time, which spilling can relieve.
#[test]
fn high_pressure_is_spilled() {
    let mut sched: Vec<ScheduledInst> = (0..20).map(iconst).collect();
    sched.push(add(20, &[0, 1]));
    sched.extend((2..20).map(|v| add(19 + v, &[18 + v, v])));
    let f = Fixture::one_block(sched);
    assert!(!f.colour().fits());
    f.allocate(&mut SlotAllocator::new());
}

#[test]
fn a_failed_allocation_gives_its_slots_back() {
    // Reads more values than there are registers, which no spill relieves.
    let f = Fixture::one_block(all_live_at_once(20));
    let mut slots = SlotAllocator::new();
    let types = &mut BTreeMap::new();
    assert!(allocate_global(&f.request(), &mut slots, types, MAX_GLOBAL_SPILL_ROUNDS).is_err());
    assert_eq!(slots.count(), 0);
}

/// What each round of the spill loop chooses, where every round finds only
/// `uncoloured` without a register.
fn choices(f: &Fixture, uncoloured: &[u32]) -> Vec<Vec<usize>> {
    let request = f.request();
    let (mut slots, mut types) = (SlotAllocator::new(), BTreeMap::new());
    let aliases = CoalesceAliases::default();
    let mut attempt = Attempt::new(&request, &mut slots, &mut types, aliases);
    let mut rounds = Vec::new();
    for _ in 0..MAX_GLOBAL_SPILL_ROUNDS {
        let interference = Interference::build(
            &request,
            &attempt.schedules,
            &attempt.block_params,
            &VRegSet::new(),
        );
        let colouring = Colouring {
            registers: BTreeMap::new(),
            gpr_overshoot: 1,
            xmm_overshoot: 0,
            over_budget: uncoloured.iter().copied().map(VReg).collect(),
            conflict: vec![],
        };
        let chosen = attempt.choose_spills(&interference, &colouring);
        if chosen.is_empty() {
            break;
        }
        attempt.spill(&chosen);
        rounds.push(chosen.into_iter().collect());
    }
    rounds
}

/// The add's first reload is live across its second, and still not worth a round.
#[test]
fn a_spill_takes_the_neighbours_then_the_value_and_never_a_reload() {
    let param = inst(0, Op::Pure(PureOp::BlockParam(0, 0, Type::I64)), &[]);
    let mut f = Fixture::one_block(vec![
        param,
        iconst(1),
        iconst(2),
        read(3, 0),
        add(4, &[1, 2]),
        read(5, 0),
    ]);
    f.block_params = vec![[0].into_iter().collect()];
    assert_eq!(choices(&f, &[0]), [[1], [2], [0]]);
}

/// Nothing in the block says where the store would go.
#[test]
fn a_parameter_without_a_marker_is_not_spilled() {
    let mut f = Fixture::one_block(vec![read(1, 0)]);
    f.block_params = vec![[0].into_iter().collect()];
    assert!(choices(&f, &[0]).is_empty());
}

#[test]
fn an_xmm_value_crosses_blocks_in_a_register() {
    let f = Fixture::new(
        vec![vec![iconst(0), addsd(1, 0)], vec![], vec![addsd(2, 1)]],
        vec![vec![1], vec![2], vec![]],
    );
    let mut slots = SlotAllocator::new();
    let allocation = f.allocate(&mut slots);
    assert!(reg_of(&allocation, 1).is_xmm());
    assert_eq!(slots.count(), 0);
}

#[test]
fn a_call_can_take_more_arguments_than_the_abi_has_registers() {
    let mut sched: Vec<ScheduledInst> = (0..8).map(iconst).collect();
    sched.push(void_call(8, &[0, 1, 2, 3, 4, 5, 6, 7]));
    sched.push(read(9, 0));
    let mut f = Fixture::one_block(sched);
    let abi = [Reg::RDI, Reg::RSI, Reg::RDX, Reg::RCX, Reg::R8, Reg::R9];
    f.call_pins = (0..).map(VReg).zip(abi).collect();
    let allocation = f.allocate(&mut SlotAllocator::new());
    // v0 is read again after the call, so it cannot stay in RDI.
    assert!(!abi.contains(&reg_of(&allocation, 0)));
    for (v, reg) in f.call_pins.iter().skip(1) {
        assert_eq!(reg_of(&allocation, v.0), *reg);
    }
}

/// The phi copies write all three at once, so two sharing a register would lose one.
#[test]
fn the_parameters_of_a_block_get_distinct_registers() {
    let param = |dst, block, idx| {
        let op = Op::Pure(PureOp::BlockParam(block, idx, Type::I64));
        inst(dst, op, &[])
    };
    let passes = |dst, args: &[u32]| {
        let positions = (0..args.len() as u32).collect();
        inst(dst, Op::Pseudo(PseudoOp::TerminatorArgs(positions)), args)
    };
    let sub = |dst, a, b| inst(dst, Op::Mach(MachOp::X86Sub), &[a, b]);
    let mut f = Fixture::new(
        vec![
            vec![iconst(0), iconst(1), iconst(2), passes(9, &[0, 1, 2])],
            vec![
                param(3, 1, 0),
                param(4, 1, 1),
                param(5, 1, 2),
                sub(6, 3, 4),
                passes(10, &[6]),
            ],
            vec![param(7, 2, 0), sub(8, 7, 7)],
        ],
        vec![vec![1], vec![2], vec![]],
    );
    f.block_params[1] = [3, 4, 5].into_iter().collect();
    f.block_params[2] = [7].into_iter().collect();
    f.copy_pairs = [(0, 3), (1, 4), (2, 5), (6, 7)]
        .map(|(src, dst)| (VReg(src), VReg(dst)))
        .to_vec();
    let allocation = f.allocate(&mut SlotAllocator::new());
    let regs: BTreeSet<Reg> = [3, 4, 5].map(|v| reg_of(&allocation, v)).into();
    assert_eq!(regs.len(), 3);
}
