//! A vector loop done two vectors at a time in registers of 32 bytes.
//!
//! ```text
//! H(v, t): if v < bound goto B else X      W(v, T): if v < wide goto R else E
//! B: t' = t + load [v]                 =>  R: T' = T + load256 [v]
//!    jump H(v + 4, t')                        jump W(v + 8, T')
//!                                          E: jump H(v, low T + high T)
//! ```
//!
//! AVX2 does to each half of a register what SSE2 does to a whole one, its shuffles
//! included. So the lower half holds what one round of the 16-byte loop computes, the upper
//! half what the next one does, and an operation on two such values is the same operation
//! ([`VecOp::is_by_halves`]). Three rules make the value of two rounds:
//!
//! - One that comes out the same in both is that twice.
//! - One each round computes from scalars is the two of them joined.
//! - Any other is its operation on the values of two rounds of its operands.
//!
//! The upper half's loads then come before the lower half's stores, so the loop has to have
//! been checked for windows of two vectors.
//!
//! The new loop goes in front of the 16-byte one, which does the vector that may be left. A
//! nest done a vector of outer iterations at a time gets one the same way ([`nest_in_front`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use crate::compile::copy_loop::{definitions, leaf, rebuild_op};
use crate::compile::indvar::{rebuild_at_entry, single_node};
use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use super::Plan;
use super::group::Group;
use super::reduce::Reduction;
use super::repeat::WideTest;
use super::splice::{Spliced, block_params, enter_instead};
use super::translate::Translator;

/// The most vectors of 16 bytes a round does, two to a register.
const MAX_VECTORS: i64 = 4;

/// The loads, stores and totals a body may have per vector for a round to do more than two.
const MAX_SHORT_BODY: usize = 3;

/// Returns how many vectors of 16 bytes a round does in a body of `ops` loads, stores and
/// totals, or `None` for a loop of `vectors` whole ones that is too short to be worth
/// entering.
pub(super) fn vectors_a_round(vectors: Option<i64>, ops: usize) -> Option<i64> {
    let enough = |per_round: &i64| vectors.is_none_or(|n| n >= 2 * per_round);
    let most = if ops <= MAX_SHORT_BODY {
        MAX_VECTORS
    } else {
        2
    };
    [most, 2].into_iter().find(enough)
}

/// What the loop's values are in one round.
struct Round {
    names: BTreeMap<ClassId, ClassId>,
    memo: HashMap<ClassId, Option<ClassId>>,
}

impl Round {
    fn new(names: BTreeMap<ClassId, ClassId>) -> Self {
        Self {
            names,
            memo: HashMap::new(),
        }
    }
}

struct Widened<'a> {
    defined: &'a BTreeSet<ClassId>,
    /// Whether every access moves by a vector from one round to the next.
    in_a_row: bool,
    rounds: [Round; 2],
    /// What values over lanes are in both rounds.
    both: HashMap<ClassId, Option<ClassId>>,
}

impl Widened<'_> {
    fn in_round(&mut self, egraph: &mut EGraph, round: usize, c: ClassId) -> Option<ClassId> {
        let Round { names, memo } = &mut self.rounds[round];
        rebuild_at_entry(egraph, c, names, self.defined, memo)
    }

    /// The scalar `c` in each of the two rounds.
    fn in_each(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<[ClassId; 2]> {
        Some([self.in_round(egraph, 0, c)?, self.in_round(egraph, 1, c)?])
    }

    /// The `V256` with what the `V128` `c` is in the first round in its lower half, and what
    /// it is in the second one in its upper half.
    fn in_both(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let c = egraph.find_immutable(c);
        if let Some(&done) = self.both.get(&c) {
            return done;
        }
        let made = self.widen(egraph, c);
        self.both.insert(c, made);
        made
    }

    fn widen(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        if egraph.class(c).ty != Type::V128 {
            return None;
        }
        match self.in_each(egraph, c) {
            Some([low, high]) if low == high => {
                return Some(Translator::vec(egraph, VecOp::Twice, &[low]));
            }
            Some(halves) => return Some(Translator::vec(egraph, VecOp::Join, &halves)),
            None => {}
        }
        let node = single_node(egraph, c)?.clone();
        let Op::Pure(PureOp::Vec(op)) = node.op else {
            return None;
        };
        if !op.is_by_halves() {
            return None;
        }
        let operands: Option<Vec<ClassId>> = node
            .children
            .iter()
            .map(|&child| self.in_both(egraph, child))
            .collect();
        Some(Translator::vec(egraph, op, &operands?))
    }

    /// Appends to `ops` what `op` does in the two rounds.
    fn effect(
        &mut self,
        egraph: &mut EGraph,
        op: &EffectfulOp,
        ops: &mut Vec<EffectfulOp>,
    ) -> Option<()> {
        match op {
            EffectfulOp::Load {
                addr, ty, result, ..
            } => {
                let at = self.in_each(egraph, addr.class())?;
                let result = egraph.find_immutable(result.class());
                let mut load = |egraph: &mut EGraph, addr: ClassId, ty: &Type| {
                    let uid = egraph.fresh_effect_uid();
                    let class = leaf(egraph, Op::Pseudo(PseudoOp::LoadResult(uid, ty.clone())));
                    ops.push(EffectfulOp::Load {
                        addr: EffOperand::Class(addr),
                        ty: ty.clone(),
                        result: EffOperand::Class(class),
                        within: None,
                        line: op.line(),
                    });
                    class
                };
                if *ty != Type::V128 {
                    // A load every lane makes. One of a lane alone moves with the counter.
                    if at[0] != at[1] {
                        return None;
                    }
                    let loaded = load(egraph, at[0], ty);
                    for round in &mut self.rounds {
                        round.names.insert(result, loaded);
                        round.memo.clear();
                    }
                    return Some(());
                }
                let both = if self.in_a_row {
                    load(egraph, at[0], &Type::V256)
                } else {
                    let halves = at.map(|addr| load(egraph, addr, ty));
                    Translator::vec(egraph, VecOp::Join, &halves)
                };
                self.both.insert(result, Some(both));
            }
            EffectfulOp::Store { addr, val, ty, .. } if *ty == Type::V128 => {
                let at = self.in_each(egraph, addr.class())?;
                let both = self.in_both(egraph, val.class())?;
                let mut store = |egraph: &mut EGraph, to: ClassId, stored: ClassId, ty: Type| {
                    let mut made = op.clone();
                    if let EffectfulOp::Store { ty: made_ty, .. } = &mut made {
                        *made_ty = ty;
                    }
                    let (addr, val) = (addr.class(), val.class());
                    rebuild_op(egraph, &mut made, &mut |_, c| {
                        Some(if c == addr {
                            to
                        } else if c == val {
                            stored
                        } else {
                            c
                        })
                    })?;
                    ops.push(made);
                    Some(())
                };
                if self.in_a_row {
                    store(egraph, at[0], both, Type::V256)?;
                } else {
                    for (to, half) in at.into_iter().zip([VecOp::LowHalf, VecOp::HighHalf]) {
                        let half = Translator::vec(egraph, half, &[both]);
                        store(egraph, to, half, Type::V128)?;
                    }
                }
            }
            _ => return None,
        }
        Some(())
    }
}

/// The parameters of the header of a loop of 16-byte vectors, by what becomes of them.
struct Params {
    types: Vec<Type>,
    classes: Vec<ClassId>,
    /// The first accumulator. Those before it are scalars.
    accumulators: usize,
    /// The induction vector, behind the accumulators.
    induction: Option<usize>,
}

impl Params {
    fn of(egraph: &EGraph, header: &BasicBlock, induction: bool) -> Option<Self> {
        let types = header.param_types.clone();
        let is_vector = |ty: &Type| *ty == Type::V128;
        Some(Self {
            classes: classes_of(egraph, header)?,
            accumulators: types.iter().position(is_vector).unwrap_or(types.len()),
            induction: induction.then(|| types.len() - 1),
            types,
        })
    }

    fn scalars(&self) -> Range<usize> {
        0..self.accumulators
    }

    fn vectors(&self) -> Range<usize> {
        self.accumulators..self.types.len()
    }
}

/// The classes of the parameters of `block`.
fn classes_of(egraph: &EGraph, block: &BasicBlock) -> Option<Vec<ClassId>> {
    (0..block.param_types.len() as u32)
        .map(|i| egraph.block_param_class(block.id, i))
        .collect()
}

/// `types` with the vectors twice as wide.
fn widened_types(types: &[Type]) -> Vec<Type> {
    let widen = |ty: &Type| match ty {
        Type::V128 => Type::V256,
        _ => ty.clone(),
    };
    types.iter().map(widen).collect()
}

/// The effects of a block that ends in a jump, and what the jump passes on.
fn work_and_args(block: &BasicBlock) -> Option<(&[EffectfulOp], Vec<ClassId>)> {
    let (last, work) = block.ops.split_last()?;
    match last {
        EffectfulOp::Jump { args, .. } => Some((work, args.class_ids().collect())),
        _ => None,
    }
}

fn block_of(func: &Function, id: BlockId) -> Option<&BasicBlock> {
    func.blocks.iter().find(|b| b.id == id)
}

/// Whether every access of `groups` moves by a vector from one round to the next.
fn all_in_a_row(groups: &[Group], step: i64) -> bool {
    step > 0
        && groups
            .iter()
            .all(|g| g.fields == 1 && !g.gathered && !g.pair)
}

impl<'a> Widened<'a> {
    /// Two rounds that start from the header values `now`, where one passes `next` back.
    fn new(
        egraph: &mut EGraph,
        params: &Params,
        defined: &'a BTreeSet<ClassId>,
        in_a_row: bool,
        next: &[ClassId],
        now: &[ClassId],
    ) -> Option<Self> {
        let named = |values: &[ClassId]| -> BTreeMap<ClassId, ClassId> {
            let names = params.classes[params.scalars()].iter().copied();
            names.zip(values.iter().copied()).collect()
        };
        let mut first = Round::new(named(now));
        let second: Option<Vec<ClassId>> = params
            .scalars()
            .map(|i| rebuild_at_entry(egraph, next[i], &first.names, defined, &mut first.memo))
            .collect();
        let second = Round::new(named(&second?));
        let vectors = params.vectors();
        let both = vectors
            .map(|i| (egraph.find_immutable(params.classes[i]), Some(now[i])))
            .collect();
        Some(Self {
            defined,
            in_a_row,
            rounds: [first, second],
            both,
        })
    }

    /// The scalar `c`, where it is the same in both rounds.
    fn in_either(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let [first, second] = self.in_each(egraph, c)?;
        (first == second).then_some(first)
    }

    /// The header values after the two rounds, where one passes `next` back.
    fn after(
        &mut self,
        egraph: &mut EGraph,
        params: &Params,
        next: &[ClassId],
    ) -> Option<Vec<ClassId>> {
        let mut after = Vec::with_capacity(next.len());
        for i in params.scalars() {
            after.push(self.in_round(egraph, 1, next[i])?);
        }
        for i in params.vectors() {
            let mut moved = self.in_both(egraph, next[i])?;
            if params.induction == Some(i) {
                // Each half has moved by one round, and is due two.
                let node = single_node(egraph, next[i])?.clone();
                let Op::Pure(PureOp::Vec(VecOp::Add(lanes))) = node.op else {
                    return None;
                };
                let param = egraph.find_immutable(params.classes[i]);
                let mut added = node.children.iter();
                let step = added.find(|&&c| egraph.find_immutable(c) != param)?;
                let step = self.in_both(egraph, *step)?;
                moved = Translator::vec(egraph, VecOp::Add(lanes), &[moved, step]);
            }
            after.push(moved);
        }
        Some(after)
    }
}

/// What [`enter`] and [`leave`] need to know about the loop of 16-byte vectors.
struct Around<'a> {
    params: Params,
    reductions: &'a [Reduction],
    lanes: Lanes,
    /// What the counter moves by in one round.
    step: i64,
}

impl Around<'_> {
    /// Makes the preheader's jump to `header` one to `wide`, with the vectors it passes made
    /// twice as wide.
    fn enter(
        &self,
        func: &mut Function,
        egraph: &mut EGraph,
        preheader_idx: usize,
        header: BlockId,
        wide: BlockId,
    ) -> Option<()> {
        enter_instead(func, preheader_idx, header, wide, Vec::new()).ok()?;
        let entry = func.blocks[preheader_idx].ops.last_mut();
        let Some(EffectfulOp::Jump { args, .. }) = entry else {
            unreachable!("the preheader enters the loop with a jump");
        };
        let mut entry: Vec<ClassId> = args.class_ids().collect();
        let vectors = entry.iter_mut().enumerate().skip(self.params.accumulators);
        for (i, arg) in vectors {
            // Every accumulator starts at its operation's identity, so a second one may too.
            *arg = if self.params.induction == Some(i) {
                let step = VecOp::Const(self.lanes.splat_bits(self.step));
                let step = Translator::vec(egraph, step, &[]);
                let second = Translator::vec(egraph, VecOp::Add(self.lanes), &[*arg, step]);
                Translator::vec(egraph, VecOp::Join, &[*arg, second])
            } else {
                Translator::vec(egraph, VecOp::Twice, &[*arg])
            };
        }
        *args = TermArgs::Classes(entry);
        Some(())
    }

    /// The block on the way out into the 16-byte loop, which gives it accumulators and an
    /// induction vector of its own size. A block, since on the edge they would be computed
    /// in the header, every round.
    fn leave(&self, egraph: &mut EGraph, id: BlockId, header: BlockId) -> BasicBlock {
        let types = widened_types(&self.params.types);
        let mut args = block_params(egraph, id, &types);
        let vectors = args.iter_mut().enumerate().skip(self.params.accumulators);
        for (i, arg) in vectors {
            let low = Translator::vec(egraph, VecOp::LowHalf, &[*arg]);
            *arg = if self.params.induction == Some(i) {
                low
            } else {
                let r = &self.reductions[i - self.params.accumulators];
                let high = Translator::vec(egraph, VecOp::HighHalf, &[*arg]);
                r.combine.in_lanes(egraph, r.acc_lanes(), low, high)
            };
        }
        block(id, types, vec![], jump(header, args))
    }
}

fn jump(target: BlockId, args: Vec<ClassId>) -> EffectfulOp {
    EffectfulOp::Jump {
        target,
        args: TermArgs::Classes(args),
    }
}

/// A header's test, which passes `out_args` on where the loop ends.
fn test(
    (cond, cc): (ClassId, CondCode),
    [inside, out]: [BlockId; 2],
    out_args: Vec<ClassId>,
    line: Line,
) -> EffectfulOp {
    EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc,
        bb_true: inside,
        bb_false: out,
        true_args: TermArgs::Classes(vec![]),
        false_args: TermArgs::Classes(out_args),
        line,
    }
}

fn block(id: BlockId, types: Vec<Type>, ops: Vec<EffectfulOp>, end: EffectfulOp) -> BasicBlock {
    let mut made = BasicBlock::new(id, types);
    made.ops = ops;
    made.ops.push(end);
    made
}

/// Puts a loop that does `vectors` of 16 bytes a round, two to a register, between the block
/// `preheader_idx` and the vector loop `spliced`. Returns its header, or `None` where the
/// body has something that is not said in halves, and then nothing was changed.
pub(super) fn in_front(
    func: &mut Function,
    egraph: &mut EGraph,
    preheader_idx: usize,
    plan: &Plan,
    spliced: &Spliced,
    (wide_test, vectors): (&WideTest, i64),
) -> Option<BlockId> {
    if plan.reductions.iter().any(|r| r.position.is_some()) {
        return None;
    }
    let header_idx = func.blocks.iter().position(|b| b.id == spliced.header)?;
    let Some(EffectfulOp::Branch { bb_true, .. }) = func.blocks[header_idx].ops.last() else {
        return None;
    };
    let body_idx = func.blocks.iter().position(|b| b.id == *bb_true)?;
    let defined = definitions(func, egraph, &BTreeSet::from([header_idx, body_idx]))?;
    let body = func.blocks[body_idx].clone();
    let (work, next) = work_and_args(&body)?;
    let around = Around {
        params: Params::of(egraph, &func.blocks[header_idx], spliced.induction)?,
        reductions: &plan.reductions,
        lanes: plan.lanes,
        step: plan.counter.step * plan.per_vector,
    };
    let params = &around.params;

    let wide_types = widened_types(&params.types);
    let [wide, wide_body, out] = std::array::from_fn(|_| func.fresh_block_id());
    let wide_params = block_params(egraph, wide, &wide_types);
    let in_a_row = all_in_a_row(&plan.groups, plan.counter.step);
    let mut ops = Vec::new();
    let mut now = wide_params.clone();
    for _ in 0..vectors / 2 {
        let mut widened = Widened::new(egraph, params, &defined, in_a_row, &next, &now)?;
        for op in work {
            widened.effect(egraph, op, &mut ops)?;
        }
        now = widened.after(egraph, params, &next)?;
    }

    around.enter(func, egraph, preheader_idx, spliced.header, wide)?;
    let compared = [wide_params[wide_test.counter], wide_test.bound];
    let cond = egraph.add_op(PureOp::Icmp(wide_test.cc), &compared);
    let stay = (cond, wide_test.cc);
    let end = test(stay, [wide_body, out], wide_params, body.end_line());
    let left = around.leave(egraph, out, spliced.header);
    func.blocks.extend([
        block(wide, wide_types, vec![], end),
        block(wide_body, vec![], ops, jump(wide, now)),
        left,
    ]);
    Some(wide)
}

/// Puts a nest that does two vectors of outer iterations a round in front of `nest`, the
/// outer header, the block before the inner loop, the inner header, its body and the block
/// after it, as [`super::outer`] made them with vectors of 16 bytes.
///
/// The inner loop runs once for both rounds, so what it is entered with, what it tests and
/// what it carries as a scalar have to be the same in the two. Returns the headers, or
/// `None` where something is not said in halves, and then nothing was changed.
pub(super) fn nest_in_front(
    func: &mut Function,
    egraph: &mut EGraph,
    preheader_idx: usize,
    nest: [BlockId; 5],
    groups: &[Group],
    (lanes, wide_test): (Lanes, &WideTest),
) -> Option<[BlockId; 2]> {
    let within = |b: &BasicBlock| nest.contains(&b.id);
    let indices = (0..func.blocks.len()).filter(|&i| within(&func.blocks[i]));
    let defined = definitions(func, egraph, &indices.collect())?;
    let blocks: Option<Vec<BasicBlock>> =
        nest.iter().map(|&id| block_of(func, id).cloned()).collect();
    let [outer, pre, inner, body, post] = &blocks?[..] else {
        unreachable!("a nest is five blocks");
    };
    let around = Around {
        // The one vector an outer header takes is the induction vector.
        params: Params::of(egraph, outer, outer.param_types.last() == Some(&Type::V128))?,
        reductions: &[],
        lanes,
        step: i64::from(lanes.count()),
    };
    let params = &around.params;
    let [wide_outer, wide_pre, wide_inner, wide_body, wide_post, out] =
        std::array::from_fn(|_| func.fresh_block_id());
    let outer_types = widened_types(&params.types);
    let outer_params = block_params(egraph, wide_outer, &outer_types);
    let inner_types = widened_types(&inner.param_types);
    let inner_params = block_params(egraph, wide_inner, &inner_types);

    let (pre_work, entry) = work_and_args(pre)?;
    let (body_work, back) = work_and_args(body)?;
    let (post_work, next) = work_and_args(post)?;
    let in_a_row = all_in_a_row(groups, 1);
    let mut widened = Widened::new(egraph, params, &defined, in_a_row, &next, &outer_params)?;
    let inner_classes = classes_of(egraph, inner)?;
    for ((class, ty), &wide) in inner_classes.iter().zip(&inner_types).zip(&inner_params) {
        let class = egraph.find_immutable(*class);
        if *ty == Type::V256 {
            widened.both.insert(class, Some(wide));
        } else {
            for round in &mut widened.rounds {
                round.names.insert(class, wide);
            }
        }
    }
    let parts = [pre_work, body_work, post_work].map(|work| {
        let mut ops = Vec::new();
        let done = work
            .iter()
            .try_for_each(|op| widened.effect(egraph, op, &mut ops));
        done.map(|()| ops)
    });
    let [Some(pre_ops), Some(body_ops), Some(post_ops)] = parts else {
        return None;
    };
    let mut pass = |egraph: &mut EGraph, args: &[ClassId]| -> Option<Vec<ClassId>> {
        let typed = args.iter().zip(&inner_types);
        typed
            .map(|(&c, ty)| match ty {
                Type::V256 => widened.in_both(egraph, c),
                _ => widened.in_either(egraph, c),
            })
            .collect()
    };
    let entry = pass(egraph, &entry)?;
    let back = pass(egraph, &back)?;
    let Some(EffectfulOp::Branch { cond, cc, .. }) = inner.ops.last() else {
        return None;
    };
    let again = (widened.in_either(egraph, cond.class())?, *cc);
    let after = widened.after(egraph, params, &next)?;

    around.enter(func, egraph, preheader_idx, outer.id, wide_outer)?;
    let compared = [outer_params[wide_test.counter], wide_test.bound];
    let cond = egraph.add_op(PureOp::Icmp(wide_test.cc), &compared);
    let stay = (cond, wide_test.cc);
    let outer_end = test(stay, [wide_pre, out], outer_params, outer.end_line());
    let inner_end = test(again, [wide_body, wide_post], vec![], inner.end_line());
    let left = around.leave(egraph, out, outer.id);
    func.blocks.extend([
        block(wide_outer, outer_types, vec![], outer_end),
        block(wide_pre, vec![], pre_ops, jump(wide_inner, entry)),
        block(wide_inner, inner_types, vec![], inner_end),
        block(wide_body, vec![], body_ops, jump(wide_inner, back)),
        block(wide_post, vec![], post_ops, jump(wide_outer, after)),
        left,
    ]);
    Some([wide_outer, wide_inner])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_does_more_where_the_body_is_short_and_the_loop_long() {
        assert_eq!(vectors_a_round(None, 2), Some(4));
        assert_eq!(vectors_a_round(None, 4), Some(2));
        assert_eq!(vectors_a_round(Some(8), 2), Some(4));
        assert_eq!(vectors_a_round(Some(6), 2), Some(2));
        assert_eq!(vectors_a_round(Some(3), 2), None);
    }
}
