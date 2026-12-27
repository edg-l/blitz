//! A loop that treats its first or its last round differently runs that round apart.
//!
//! ```text
//! for (i = 0; i < 16; i++) o[(i + 1) * (i < 15)] += c;
//!     =>  for (i = 0; i < 15; i++) o[i + 1] += c;   o[0] += c;
//! ```
//!
//! The choice costs a comparison and a conditional move on every round. What costs more is that nothing
//! can be known of the address it makes: here every round waits for the store of the one before,
//! which [`super::carry`] keeps in a register once the address is `i + 1`.
//!
//! The loop is copied. The copy runs the rounds up to the change and enters the loop for the
//! others, and in each of the two the choice is made. The one with a single round is no loop for
//! long: [`super::unroll::run_single_rounds`] makes straight code of it. Values read after the loop
//! still are the loop's own, which every path goes through last.
//!
//! A branch on the counter is no reason to split, since the processor predicts it. It is decided along
//! with the choices. Nor is a choice in a loop with a call, which costs more than it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::algebraic::eval_icmp;
use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PureOp};

use super::cfg::collect_block_roots;
use super::copy_loop::{definitions, leaf, name_results, param, rebuild_op, retarget};
use super::dce::eliminate_unreachable_blocks;
use super::indvar::{header_edges, rebuild_at_entry, single_node};
use super::licm::{LoopInfo, detect_loops};
use super::unroll::{Plan, Take, plan};

/// Splits every loop that qualifies. Returns whether any did.
pub(super) fn run_split_rounds(func: &mut Function, egraph: &mut EGraph) -> bool {
    let mut changed = false;
    let mut refused: BTreeSet<BlockId> = BTreeSet::new();
    let mut loops = detect_loops(func);
    while let Some(loop_info) = loops
        .iter()
        .find(|l| !refused.contains(&func.blocks[l.header_idx].id))
    {
        let header = func.blocks[loop_info.header_idx].id;
        let split = plan(func, egraph, loop_info, &loops, Take::Split)
            .and_then(|plan| split(func, egraph, loop_info, &plan));
        let Some(rounds) = split else {
            refused.insert(header);
            continue;
        };
        crate::trace::fired("split-rounds");
        if crate::trace::enabled_for("split-rounds", &func.name) {
            eprintln!("[split-rounds] fn={}: b{header} after {rounds}", func.name);
        }
        eliminate_unreachable_blocks(func);
        loops = detect_loops(func);
        changed = true;
    }
    changed
}

/// What the counter decides in some rounds: whether `cc` holds between two sides.
struct Choice {
    cc: CondCode,
    a: Side,
    b: Side,
}

/// What a comparison reads.
enum Side {
    Counter,
    /// The counter's value in the next round.
    Next,
    Constant(i64),
}

impl Choice {
    /// The choice that `flags` and `cc` make, if the counter alone does.
    fn new(egraph: &EGraph, plan: &Plan, flags: ClassId, cc: CondCode) -> Option<Self> {
        let node = single_node(egraph, flags)?;
        let (Op::Pure(PureOp::Icmp(_)), &[a, b]) = (&node.op, &node.children[..]) else {
            return None;
        };
        let side = |c: ClassId| {
            let c = egraph.find_immutable(c);
            if c == plan.counter {
                Some(Side::Counter)
            } else if c == plan.next {
                Some(Side::Next)
            } else {
                egraph.get_constant(c).map(|(k, _)| Side::Constant(k))
            }
        };
        let (a, b) = (side(a)?, side(b)?);
        Some(Self { cc, a, b })
    }

    /// Its answer in round `round`.
    fn answer(&self, plan: &Plan, round: usize) -> Option<bool> {
        let value = |side: &Side| match side {
            Side::Counter => plan.values[round],
            Side::Next => *plan.values.get(round + 1).unwrap_or(&plan.left_at),
            Side::Constant(k) => *k,
        };
        eval_icmp(&self.cc, value(&self.a), value(&self.b))
    }

    /// Its answer in all of `rounds`, or `None` where it changes.
    fn settled(&self, plan: &Plan, mut rounds: std::ops::Range<usize>) -> Option<bool> {
        let first = self.answer(plan, rounds.next()?)?;
        rounds
            .all(|round| self.answer(plan, round) == Some(first))
            .then_some(first)
    }
}

/// The classes the loop computes that choose between two values by the counter, lowest first, with
/// what they choose from.
fn choices(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    plan: &Plan,
) -> BTreeMap<ClassId, (Choice, [ClassId; 2])> {
    let mut found = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut stack: Vec<ClassId> = loop_info
        .body
        .iter()
        .flat_map(|&b| collect_block_roots(&func.blocks[b], egraph))
        .collect();
    while let Some(c) = stack.pop() {
        if c == ClassId::NONE || !seen.insert(egraph.find_immutable(c)) {
            continue;
        }
        let c = egraph.find_immutable(c);
        let Some(node) = single_node(egraph, c) else {
            continue;
        };
        stack.extend(node.children.iter().copied());
        if let (Op::Pure(PureOp::Select(cc)), &[flags, yes, no]) = (&node.op, &node.children[..])
            && let Some(choice) = Choice::new(egraph, plan, flags, *cc)
        {
            found.insert(c, (choice, [yes, no]));
        }
    }
    found
}

/// Splits the loop where its choices change, behind the first round or in front of the last. Returns the
/// rounds in front of the split.
fn split(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    plan: &Plan,
) -> Option<usize> {
    let rounds = plan.values.len();
    let calls = loop_info.body.iter().any(|&b| {
        let ops = &func.blocks[b].ops;
        ops.iter().any(|op| matches!(op, EffectfulOp::Call { .. }))
    });
    if rounds < 3 || calls {
        return None;
    }
    let choices = choices(func, egraph, loop_info, plan);
    let changing = |at: usize| {
        let changes = |c: &Choice| {
            c.settled(plan, 0..rounds).is_none()
                && c.settled(plan, 0..at).is_some()
                && c.settled(plan, at..rounds).is_some()
        };
        choices.values().filter(|(c, _)| changes(c)).count()
    };
    let at = [rounds - 1, 1]
        .into_iter()
        .max_by_key(|&at| changing(at))
        .filter(|&at| changing(at) > 0)?;
    let defined = definitions(func, egraph, &loop_info.body)?;
    let bound = bound_before(egraph, func, loop_info, plan, at)?;
    let edges = header_edges(func, egraph, loop_info)?;
    let front = copy_front(func, egraph, loop_info, plan, &choices, &defined, at, bound)?;
    decide_rest(func, egraph, loop_info, plan, &choices, &defined, at)?;

    let header_id = func.blocks[loop_info.header_idx].id;
    let copied_header = front[0].id;
    let enter = func.blocks[edges.preheader_idx].ops.last_mut()?;
    retarget(enter, &BTreeMap::from([(header_id, copied_header)]));
    func.blocks.extend(front);
    Some(at)
}

/// The header's test for the first `at` rounds alone.
fn bound_before(
    egraph: &EGraph,
    func: &Function,
    loop_info: &LoopInfo,
    plan: &Plan,
    at: usize,
) -> Option<i64> {
    let EffectfulOp::Branch { cond, cc, .. } = func.blocks[loop_info.header_idx].ops.last()? else {
        return None;
    };
    let test = single_node(egraph, cond.class())?;
    let first = egraph.find_immutable(test.children[0]) == plan.counter;
    [plan.values[at], plan.values[at - 1]]
        .into_iter()
        .find(|&bound| {
            (0..=at).all(|round| {
                let value = plan.values[round];
                let (a, b) = if first {
                    (value, bound)
                } else {
                    (bound, value)
                };
                eval_icmp(cc, a, b) == Some(round < at)
            })
        })
}

/// Puts what `choices` choose in all of `rounds` in the place of the choices, in `names`.
fn decide(
    egraph: &mut EGraph,
    plan: &Plan,
    choices: &BTreeMap<ClassId, (Choice, [ClassId; 2])>,
    rounds: &std::ops::Range<usize>,
    defined: &BTreeSet<ClassId>,
    names: &mut BTreeMap<ClassId, ClassId>,
) {
    // A choice between two others comes after them, as it was made later.
    for (&class, (choice, [yes, no])) in choices {
        if let Some(answer) = choice.settled(plan, rounds.clone()) {
            let chosen = if answer { *yes } else { *no };
            let chosen = rebuild_at_entry(egraph, chosen, names, defined, &mut HashMap::new());
            names.extend(chosen.map(|chosen| (class, chosen)));
        }
    }
}

/// The jump that `op` is in `rounds`, where it is a branch that the counter decides.
fn decided_branch(
    egraph: &EGraph,
    plan: &Plan,
    op: &EffectfulOp,
    rounds: &std::ops::Range<usize>,
) -> Option<EffectfulOp> {
    let EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        true_args,
        false_args,
        ..
    } = op
    else {
        return None;
    };
    let choice = Choice::new(egraph, plan, cond.class(), *cc)?;
    let (target, args) = if choice.settled(plan, rounds.clone())? {
        (*bb_true, true_args.clone())
    } else {
        (*bb_false, false_args.clone())
    };
    Some(EffectfulOp::Jump { target, args })
}

/// A copy of the loop for the first `at` rounds, the header first. It leaves into the loop's own header.
#[expect(
    clippy::too_many_arguments,
    reason = "the loop and all that is known of it"
)]
fn copy_front(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    plan: &Plan,
    choices: &BTreeMap<ClassId, (Choice, [ClassId; 2])>,
    defined: &BTreeSet<ClassId>,
    at: usize,
    bound: i64,
) -> Option<Vec<BasicBlock>> {
    let header = loop_info.header_idx;
    let body = loop_info.body.iter().copied().filter(|&b| b != header);
    let blocks: Vec<usize> = std::iter::once(header).chain(body).collect();
    let mut uid = egraph.fresh_effect_uid();
    let (mut names, mut ids) = (BTreeMap::new(), BTreeMap::new());
    for &b in &blocks {
        let id = func.fresh_block_id();
        ids.insert(func.blocks[b].id, id);
        let params: Vec<(u32, ClassId)> = egraph.block_params_of(func.blocks[b].id).collect();
        for (i, class) in params {
            let ty = func.blocks[b].param_types[i as usize].clone();
            names.insert(class, param(egraph, id, i, ty));
        }
        name_results(egraph, &func.blocks[b], &mut uid, &mut names);
    }
    let rounds = 0..at;
    decide(egraph, plan, choices, &rounds, defined, &mut names);
    let mut memo = HashMap::new();
    let mut rebuild =
        |egraph: &mut EGraph, c| rebuild_at_entry(egraph, c, &names, defined, &mut memo);

    let mut copies = Vec::new();
    for &b in &blocks {
        let source = &func.blocks[b];
        let mut copy = BasicBlock::new(ids[&source.id], source.param_types.clone());
        copy.rare = source.rare;
        for op in &source.ops {
            let decided = (b != header).then(|| decided_branch(egraph, plan, op, &rounds));
            let mut op = decided.flatten().unwrap_or_else(|| op.clone());
            rebuild_op(egraph, &mut op, &mut rebuild)?;
            copy.ops.push(op);
        }
        retarget(copy.ops.last_mut()?, &ids);
        copies.push(copy);
    }

    // The copy's own bound, and out of it into the loop with what the copy holds then.
    let ty = egraph.class(plan.counter).ty.clone();
    let mut constant = |value| leaf(egraph, Op::Pure(PureOp::Iconst(value, ty.clone())));
    let (bound, reached) = (constant(bound), constant(plan.values[at]));
    let EffectfulOp::Branch { cond, .. } = func.blocks[header].ops.last()? else {
        return None;
    };
    let test = single_node(egraph, cond.class())?.clone();
    let counter = names[&plan.counter];
    let children = if egraph.find_immutable(test.children[0]) == plan.counter {
        smallvec![counter, bound]
    } else {
        smallvec![bound, counter]
    };
    let test = egraph.add(ENode {
        op: test.op,
        children,
    });
    let passed = (0..func.blocks[header].param_types.len() as u32)
        .map(|i| {
            let class = egraph.block_param_class(func.blocks[header].id, i)?;
            Some(if class == plan.counter {
                reached
            } else {
                names[&class]
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let EffectfulOp::Branch {
        cond,
        bb_false,
        false_args,
        ..
    } = copies[0].ops.last_mut()?
    else {
        return None;
    };
    *cond = EffOperand::Class(test);
    *bb_false = func.blocks[header].id;
    *false_args = TermArgs::classes(passed);
    Some(copies)
}

/// Decides in the loop itself what its choices are from round `at` on.
fn decide_rest(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    plan: &Plan,
    choices: &BTreeMap<ClassId, (Choice, [ClassId; 2])>,
    defined: &BTreeSet<ClassId>,
    at: usize,
) -> Option<()> {
    let rounds = at..plan.values.len();
    let mut names: BTreeMap<ClassId, ClassId> = defined.iter().map(|&c| (c, c)).collect();
    decide(egraph, plan, choices, &rounds, defined, &mut names);
    let mut memo = HashMap::new();
    let mut rebuild =
        |egraph: &mut EGraph, c| rebuild_at_entry(egraph, c, &names, defined, &mut memo);
    let mut decided = Vec::new();
    for &b in loop_info
        .body
        .iter()
        .filter(|&&b| b != loop_info.header_idx)
    {
        let mut ops = func.blocks[b].ops.clone();
        for op in &mut ops {
            if let Some(jump) = decided_branch(egraph, plan, op, &rounds) {
                *op = jump;
            }
            rebuild_op(egraph, op, &mut rebuild)?;
        }
        decided.push((b, ops));
    }
    for (b, ops) in decided {
        func.blocks[b].ops = ops;
    }
    Some(())
}
