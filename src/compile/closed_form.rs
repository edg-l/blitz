//! A loop that only counts and sums is replaced by what it computes.
//!
//! ```text
//! H(n, acc): if n > 0 goto B else X       P: if n0 > 0 goto F else H(n0, acc0)
//! B: jump H(n - 1, acc + n * 3)      =>   F: jump H(n_final, acc_final)
//!                                         H(n, acc): jump X
//! ```
//!
//! The header stays, and what enters it is what the loop would have left in it. Every
//! later use of a header parameter is then right as it stands.
//!
//! # The formula
//!
//! With `T` iterations, a parameter whose step is `a + b*k` in iteration `k` ends at
//! `p0 + a*T + b*T(T-1)/2`. All of it holds modulo the width of the parameter, so a
//! total that wraps comes out the same. Halving the product does not, and
//! `(T >> 1) * ((T - 1) | 1)` halves whichever factor is even before multiplying.
//!
//! # What it asks
//!
//! - The body is a chain of blocks that do nothing but jump, and the header's test is
//!   the only way out. A loop that loads, stores or calls stays.
//! - The test compares a counter that steps by one with a value the loop leaves alone,
//!   and `T` fits the counter's width. `i <= n` runs forever where `n` is the largest
//!   value of its type, so `n` has to be shown smaller.
//! - Every parameter steps by something linear in the loop's counters. An extension is
//!   linear only over the counter the test bounds, which cannot wrap.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::egraph::known_bits::type_mask;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use super::cfg::predecessor_indices;
use super::dce::eliminate_unreachable_blocks;
use super::indvar::{
    InductionVar, entry_values, header_arg, header_edges, induction_vars, is_invariant,
    largest_value, rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

/// Replaces every loop that qualifies. Returns whether any did.
pub(super) fn run_closed_form(func: &mut Function, egraph: &mut EGraph) -> bool {
    let candidates: Vec<LoopInfo> = detect_loops(func)
        .into_iter()
        .filter(|l| only_computes(func, l))
        .collect();
    if candidates.is_empty() {
        return false;
    }
    let preds = predecessor_indices(func);
    let plans: Vec<(LoopInfo, Plan)> = candidates
        .into_iter()
        .filter_map(|l| plan(func, egraph, &l, &preds).map(|plan| (l, plan)))
        .collect();
    // Blocks are only appended until the last loop is done, so the indices hold.
    let mut replaced = false;
    for (loop_info, plan) in &plans {
        replaced |= replace(func, egraph, loop_info, plan).is_some();
    }
    if replaced {
        eliminate_unreachable_blocks(func);
    }
    replaced
}

/// Whether the loop's one way out is its header's branch and no block of it has an
/// effect.
fn only_computes(func: &Function, loop_info: &LoopInfo) -> bool {
    loop_info.latches.len() == 1
        && loop_info.body.iter().all(|&b| {
            let is_header = b == loop_info.header_idx;
            match func.blocks[b].ops.as_slice() {
                [EffectfulOp::Branch { .. }] => is_header,
                [EffectfulOp::Jump { .. }] => !is_header,
                _ => false,
            }
        })
}

/// What a loop computes, in terms of its header's parameters.
struct Plan {
    /// The counter the exit test bounds.
    counter: ClassId,
    counter_ty: Type,
    up: bool,
    /// What the counter is compared with.
    limit: ClassId,
    /// Whether the body also runs for `counter == limit`.
    inclusive: bool,
    recurrences: Vec<Recurrence>,
}

/// One header parameter: its value in the next iteration is itself plus a step.
struct Recurrence {
    param: ClassId,
    ty: Type,
    next: ClassId,
    /// How much the step changes from one iteration to the next.
    slope: i64,
}

fn plan(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    preds: &[super::cfg::BlockList],
) -> Option<Plan> {
    let header = &func.blocks[loop_info.header_idx];
    let steps: BTreeMap<ClassId, i64> = induction_vars(func, egraph, loop_info)
        .iter()
        .map(|iv: &InductionVar| (iv.class, iv.step))
        .collect();
    let mut walk = StepWalk {
        egraph,
        steps: &steps,
        loop_defined: collect_loop_defined_classes(func, egraph, &loop_info.body),
        invariant: HashMap::new(),
        bounded: None,
    };
    let test = exit_test(func, egraph, loop_info, preds, &mut walk)?;
    walk.bounded = test.extends.map(|signed| (test.counter, signed));

    let mut recurrences = Vec::new();
    for (index, ty) in header.param_types.iter().enumerate() {
        let param = egraph.block_param_class(header.id, index as u32)?;
        let next = header_arg(func, loop_info.latches[0], header.id, index)?;
        if steps.get(&param) != Some(&0) && !matches!(ty, Type::I32 | Type::I64) {
            return None;
        }
        let shape = walk.shape(next, param, 0)?;
        if shape.carried != 1 {
            return None;
        }
        recurrences.push(Recurrence {
            param,
            ty: ty.clone(),
            next,
            slope: shape.slope,
        });
    }
    Some(Plan {
        counter: test.counter,
        counter_ty: egraph.class(test.counter).ty.clone(),
        up: test.up,
        limit: test.limit,
        inclusive: test.inclusive,
        recurrences,
    })
}

struct ExitTest {
    counter: ClassId,
    up: bool,
    limit: ClassId,
    inclusive: bool,
    /// Whether sign (`true`) or zero (`false`) extension of the counter steps as the
    /// counter does. An equality test bounds neither.
    extends: Option<bool>,
}

fn exit_test(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    preds: &[super::cfg::BlockList],
    walk: &mut StepWalk,
) -> Option<ExitTest> {
    let Some(EffectfulOp::Branch {
        cond, cc, bb_true, ..
    }) = func.blocks[loop_info.header_idx].ops.last()
    else {
        return None;
    };
    let stays = |id: BlockId| loop_info.body.iter().any(|&b| func.blocks[b].id == id);
    let cc = if stays(*bb_true) { *cc } else { cc.negated() };
    let compare = single_node(egraph, cond.class())?;
    if !matches!(compare.op, Op::Pure(PureOp::Icmp(_))) {
        return None;
    }
    let [a, b] = [0, 1].map(|i| egraph.find_immutable(compare.children[i]));
    let counts = |c: ClassId| matches!(walk.steps.get(&c), Some(1 | -1));
    let (counter, limit, cc) = if counts(a) {
        (a, b, cc)
    } else if counts(b) {
        (b, a, cc.swapped()?)
    } else {
        return None;
    };
    let ty = egraph.class(counter).ty.clone();
    if !matches!(ty, Type::I32 | Type::I64) || !walk.is_invariant(limit) {
        return None;
    }

    let up = walk.steps[&counter] == 1;
    let (inclusive, extends) = match (cc, up) {
        (CondCode::Slt, true) | (CondCode::Sgt, false) => (false, Some(true)),
        (CondCode::Sle, true) | (CondCode::Sge, false) => (true, Some(true)),
        (CondCode::Ult, true) | (CondCode::Ugt, false) => (false, Some(false)),
        (CondCode::Ule, true) | (CondCode::Uge, false) => (true, Some(false)),
        (CondCode::Ne, _) => (false, None),
        _ => return None,
    };
    if inclusive {
        let signed = extends == Some(true);
        let mask = type_mask(&ty);
        let ends = match (egraph.get_constant(limit), up) {
            (Some((v, _)), true) if signed => v as u64 & mask != mask >> 1,
            (Some((v, _)), true) => v as u64 & mask != mask,
            (Some((v, _)), false) if signed => v as u64 & mask != (mask >> 1) + 1,
            (Some((v, _)), false) => v as u64 & mask != 0,
            (None, true) => {
                let most = largest_value(func, egraph, &|| preds, limit, &mut BTreeMap::new())?;
                most < if signed { mask >> 1 } else { mask }
            }
            (None, false) => false,
        };
        if !ends {
            return None;
        }
    }
    Some(ExitTest {
        counter,
        up,
        limit,
        inclusive,
        extends,
    })
}

/// A value as `carried * p + step`, for the parameter `p` it was asked about.
#[derive(Clone, Copy)]
struct Shape {
    carried: i64,
    /// How much the value changes per iteration beside what `p` contributes.
    slope: i64,
}

/// Finds how a value moves from one iteration to the next. Coefficients wrap: they are
/// used modulo the width of the value.
struct StepWalk<'a> {
    egraph: &'a EGraph,
    /// The header parameters that step by a constant.
    steps: &'a BTreeMap<ClassId, i64>,
    loop_defined: BTreeSet<ClassId>,
    invariant: HashMap<ClassId, bool>,
    /// The counter the exit test keeps from wrapping, and whether as a signed value.
    bounded: Option<(ClassId, bool)>,
}

impl StepWalk<'_> {
    fn is_invariant(&mut self, c: ClassId) -> bool {
        is_invariant(
            self.egraph,
            c,
            self.steps,
            &self.loop_defined,
            &mut self.invariant,
        )
    }

    fn shape(&mut self, c: ClassId, param: ClassId, depth: u32) -> Option<Shape> {
        // Shared operands make the walk exponential in the depth.
        if depth > 8 {
            return None;
        }
        let c = self.egraph.find_immutable(c);
        let still = |slope| Some(Shape { carried: 0, slope });
        if c == param {
            return Some(Shape {
                carried: 1,
                slope: 0,
            });
        }
        if let Some(&step) = self.steps.get(&c) {
            return still(step);
        }
        if self.is_invariant(c) {
            return still(0);
        }
        let egraph = self.egraph;
        let node = single_node(egraph, c)?;
        let Op::Pure(op) = &node.op else {
            return None;
        };
        let constant = |i: usize| egraph.get_constant(node.children[i]).map(|(v, _)| v);
        match op {
            PureOp::Add | PureOp::Sub => {
                let a = self.shape(node.children[0], param, depth + 1)?;
                let b = self.shape(node.children[1], param, depth + 1)?;
                let sign = if *op == PureOp::Add { 1 } else { -1 };
                Some(Shape {
                    carried: a.carried.wrapping_add(b.carried.wrapping_mul(sign)),
                    slope: a.slope.wrapping_add(b.slope.wrapping_mul(sign)),
                })
            }
            PureOp::Mul | PureOp::Shl => {
                let (value, factor) = match (op, constant(0), constant(1)) {
                    (PureOp::Mul, _, Some(k)) => (0, k),
                    (PureOp::Mul, Some(k), _) => (1, k),
                    (PureOp::Shl, _, Some(k)) => {
                        let width = egraph.class(c).ty.bit_width();
                        let by = u32::try_from(k).ok().filter(|&by| by < width)?;
                        (0, 1i64.wrapping_shl(by))
                    }
                    _ => return None,
                };
                let of = self.shape(node.children[value], param, depth + 1)?;
                Some(Shape {
                    carried: of.carried.wrapping_mul(factor),
                    slope: of.slope.wrapping_mul(factor),
                })
            }
            PureOp::Trunc(_) => self.shape(node.children[0], param, depth + 1),
            PureOp::Sext(_) | PureOp::Zext(_) => {
                let signed = matches!(op, PureOp::Sext(_));
                let of = egraph.find_immutable(node.children[0]);
                (self.bounded == Some((of, signed)))
                    .then(|| still(self.steps[&of]))
                    .flatten()
            }
            _ => None,
        }
    }
}

/// Puts the formulas in front of the loop and takes its back edge away.
fn replace(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    plan: &Plan,
) -> Option<()> {
    let edges = header_edges(func, egraph, loop_info)?;
    let entry = entry_values(func, egraph, loop_info, &edges)?;
    let loop_defined = collect_loop_defined_classes(func, egraph, &loop_info.body);
    let mut memo = HashMap::new();

    let header_id = func.blocks[loop_info.header_idx].id;
    let Some(EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        true_args,
        false_args,
        line,
    }) = func.blocks[loop_info.header_idx].ops.last().cloned()
    else {
        return None;
    };
    let enters_on_true = loop_info.body.iter().any(|&b| func.blocks[b].id == bb_true);
    let cond = rebuild_at_entry(egraph, cond.class(), &entry, &loop_defined, &mut memo)?;
    let limit = rebuild_at_entry(egraph, plan.limit, &entry, &loop_defined, &mut memo)?;

    let trips = Trips::new(egraph, plan, entry[&plan.counter], limit);
    let mut finals = Vec::new();
    for recurrence in &plan.recurrences {
        let start = entry[&recurrence.param];
        if egraph.find_immutable(recurrence.next) == recurrence.param {
            finals.push(start);
            continue;
        }
        if recurrence.param == plan.counter {
            // The first value the test turns away.
            let past = i64::from(plan.inclusive) * if plan.up { 1 } else { -1 };
            let past = iconst(egraph, past, &recurrence.ty);
            finals.push(egraph.add_op(PureOp::Add, &[limit, past]));
            continue;
        }
        // The step in the first iteration is the next value with the parameter zero.
        let mut without = entry.clone();
        without.insert(recurrence.param, iconst(egraph, 0, &recurrence.ty));
        let first = rebuild_at_entry(
            egraph,
            recurrence.next,
            &without,
            &loop_defined,
            &mut HashMap::new(),
        )?;
        let sum = trips.sum(egraph, first, recurrence.slope, &recurrence.ty);
        finals.push(egraph.add_op(PureOp::Add, &[start, sum]));
    }

    let formula_id = func.fresh_block_id();
    let mut formula = BasicBlock::new(formula_id, Vec::new());
    formula.ops.push(EffectfulOp::Jump {
        target: header_id,
        args: TermArgs::Classes(finals),
    });
    func.blocks.push(formula);

    let Some(EffectfulOp::Jump { args: initial, .. }) = func.blocks[edges.preheader_idx].ops.pop()
    else {
        unreachable!("header_edges returns a block that jumps to the header");
    };
    let (skip, run) = ((header_id, initial), (formula_id, TermArgs::default()));
    let (on_true, on_false) = if enters_on_true {
        (run, skip)
    } else {
        (skip, run)
    };
    func.blocks[edges.preheader_idx]
        .ops
        .push(EffectfulOp::Branch {
            cond: EffOperand::Class(cond),
            cc,
            bb_true: on_true.0,
            bb_false: on_false.0,
            true_args: on_true.1,
            false_args: on_false.1,
            line,
        });

    let (target, args) = if enters_on_true {
        (bb_false, false_args)
    } else {
        (bb_true, true_args)
    };
    *func.blocks[loop_info.header_idx].ops.last_mut()? = EffectfulOp::Jump { target, args };
    if crate::trace::enabled_for("closed-form", &func.name) {
        eprintln!("[closed-form] {}: loop at block {header_id}", func.name);
    }
    crate::trace::fired("closed-form");
    Some(())
}

/// The constant `v` modulo the width of `ty`.
fn iconst(egraph: &mut EGraph, v: i64, ty: &Type) -> ClassId {
    let shift = 64 - ty.bit_width();
    egraph.add_op(PureOp::Iconst((v << shift) >> shift, ty.clone()), &[])
}

/// How often the loop runs, given that it runs at all.
struct Trips {
    count: ClassId,
    ty: Type,
}

impl Trips {
    fn new(egraph: &mut EGraph, plan: &Plan, start: ClassId, limit: ClassId) -> Self {
        let ty = plan.counter_ty.clone();
        let (high, low) = if plan.up {
            (limit, start)
        } else {
            (start, limit)
        };
        let mut count = egraph.add_op(PureOp::Sub, &[high, low]);
        if plan.inclusive {
            let one = iconst(egraph, 1, &ty);
            count = egraph.add_op(PureOp::Add, &[count, one]);
        }
        Trips { count, ty }
    }

    /// `first*T + slope*T(T-1)/2` in type `ty`.
    fn sum(&self, egraph: &mut EGraph, first: ClassId, slope: i64, ty: &Type) -> ClassId {
        // `T` is unsigned, and `T(T-1)/2` needs one bit more of it than the result has.
        let widens = ty.bit_width() > self.ty.bit_width();
        let narrows = ty.bit_width() < self.ty.bit_width();
        let (count, wide) = if widens {
            let count = egraph.add_op(PureOp::Zext(ty.clone()), &[self.count]);
            (count, ty.clone())
        } else {
            (self.count, self.ty.clone())
        };
        let fit = |egraph: &mut EGraph, c: ClassId| {
            if narrows {
                egraph.add_op(PureOp::Trunc(ty.clone()), &[c])
            } else {
                c
            }
        };

        let times = fit(egraph, count);
        let steady = egraph.add_op(PureOp::Mul, &[first, times]);
        let slope = iconst(egraph, slope, ty);
        if egraph.get_constant(slope).is_some_and(|(v, _)| v == 0) {
            return steady;
        }
        let one = iconst(egraph, 1, &wide);
        let half = egraph.add_op(PureOp::Shr, &[count, one]);
        let less = egraph.add_op(PureOp::Sub, &[count, one]);
        let odd = egraph.add_op(PureOp::Or, &[less, one]);
        let pairs = egraph.add_op(PureOp::Mul, &[half, odd]);
        let pairs = fit(egraph, pairs);
        let growing = egraph.add_op(PureOp::Mul, &[pairs, slope]);
        egraph.add_op(PureOp::Add, &[steady, growing])
    }
}
