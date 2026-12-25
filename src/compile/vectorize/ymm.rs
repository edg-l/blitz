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
//! The new loop goes in front of the 16-byte one, which does the vector that may be left.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::compile::copy_loop::{definitions, leaf, rebuild_op};
use crate::compile::indvar::{rebuild_at_entry, single_node};
use crate::egraph::EGraph;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::VecOp;

use super::Plan;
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

/// The parameters of the vector header, by what becomes of them.
struct Params {
    types: Vec<Type>,
    classes: Vec<ClassId>,
    /// The first accumulator. Those before it are scalars.
    accumulators: usize,
    /// The induction vector, behind the accumulators.
    induction: Option<usize>,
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
    (test, vectors): (&WideTest, i64),
) -> Option<BlockId> {
    let header = spliced.header;
    let at = |id| func.blocks.iter().position(|b| b.id == id);
    let header_idx = at(header)?;
    let Some(EffectfulOp::Branch { bb_true, .. }) = func.blocks[header_idx].ops.last() else {
        return None;
    };
    let body_idx = at(*bb_true)?;
    let defined = definitions(func, egraph, &BTreeSet::from([header_idx, body_idx]))?;
    let body = func.blocks[body_idx].clone();
    let types = func.blocks[header_idx].param_types.clone();
    let classes: Option<Vec<ClassId>> = (0..types.len())
        .map(|i| egraph.block_param_class(header, i as u32))
        .collect();
    let params = Params {
        accumulators: types
            .iter()
            .position(|t| *t == Type::V128)
            .unwrap_or(types.len()),
        induction: spliced.induction.then(|| types.len() - 1),
        types,
        classes: classes?,
    };
    if plan.reductions.iter().any(|r| r.position.is_some()) {
        return None;
    }

    let wide_types: Vec<Type> = params
        .types
        .iter()
        .map(|ty| match ty {
            Type::V128 => Type::V256,
            _ => ty.clone(),
        })
        .collect();
    let wide = func.fresh_block_id();
    let work = func.fresh_block_id();
    let out = func.fresh_block_id();
    let wide_params = block_params(egraph, wide, &wide_types);
    let in_a_row = plan
        .groups
        .iter()
        .all(|g| g.fields == 1 && !g.gathered && !g.pair)
        && plan.counter.step > 0;
    let mut ops = Vec::new();
    let mut now = wide_params.clone();
    for _ in 0..vectors / 2 {
        now = two_rounds(egraph, &body, &params, &defined, in_a_row, now, &mut ops)?;
    }
    ops.push(EffectfulOp::Jump {
        target: wide,
        args: TermArgs::Classes(now),
    });

    enter_instead(func, preheader_idx, header, wide, Vec::new()).ok()?;
    let entry = func.blocks[preheader_idx].ops.last_mut();
    let Some(EffectfulOp::Jump { args, .. }) = entry else {
        unreachable!("the preheader enters the loop with a jump");
    };
    let mut entry: Vec<ClassId> = args.class_ids().collect();
    for i in params.accumulators..entry.len() {
        // Every accumulator starts at its operation's identity, so a second one may too.
        entry[i] = if params.induction == Some(i) {
            let step = step_of(egraph, plan);
            let second = Translator::vec(egraph, VecOp::Add(plan.lanes), &[entry[i], step]);
            Translator::vec(egraph, VecOp::Join, &[entry[i], second])
        } else {
            Translator::vec(egraph, VecOp::Twice, &[entry[i]])
        };
    }
    *args = TermArgs::Classes(entry);

    let cond = egraph.add_op(
        PureOp::Icmp(test.cc),
        &[wide_params[test.counter], test.bound],
    );
    let mut wide_header = BasicBlock::new(wide, wide_types.clone());
    wide_header.ops.push(EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc: test.cc,
        bb_true: work,
        bb_false: out,
        true_args: TermArgs::Classes(vec![]),
        false_args: TermArgs::Classes(wide_params),
        line: body.end_line(),
    });
    let mut wide_body = BasicBlock::new(work, vec![]);
    wide_body.ops = ops;
    let left = leave(egraph, plan, &params, out, header, wide_types);
    func.blocks.extend([wide_header, wide_body, left]);
    Some(wide)
}

/// What the induction vector moves by in one round of the 16-byte loop.
fn step_of(egraph: &mut EGraph, plan: &Plan) -> ClassId {
    let step = plan.lanes.splat_bits(plan.counter.step * plan.per_vector);
    Translator::vec(egraph, VecOp::Const(step), &[])
}

/// The block on the way out into the 16-byte loop, which gives it accumulators and an
/// induction vector of its own size. A block, since on the edge they would be computed in
/// the header, every round.
fn leave(
    egraph: &mut EGraph,
    plan: &Plan,
    params: &Params,
    id: BlockId,
    header: BlockId,
    types: Vec<Type>,
) -> BasicBlock {
    let mut args = block_params(egraph, id, &types);
    for (i, arg) in args.iter_mut().enumerate().skip(params.accumulators) {
        let low = Translator::vec(egraph, VecOp::LowHalf, &[*arg]);
        *arg = if params.induction == Some(i) {
            low
        } else {
            let r = &plan.reductions[i - params.accumulators];
            let high = Translator::vec(egraph, VecOp::HighHalf, &[*arg]);
            r.combine.in_lanes(egraph, r.acc_lanes(), low, high)
        };
    }
    let mut block = BasicBlock::new(id, types);
    block.ops.push(EffectfulOp::Jump {
        target: header,
        args: TermArgs::Classes(args),
    });
    block
}

/// Appends two rounds of `body` from the header values `now` to `ops`, and returns the header
/// values after them.
fn two_rounds(
    egraph: &mut EGraph,
    body: &BasicBlock,
    params: &Params,
    defined: &BTreeSet<ClassId>,
    in_a_row: bool,
    now: Vec<ClassId>,
    ops: &mut Vec<EffectfulOp>,
) -> Option<Vec<ClassId>> {
    let (last, work) = body.ops.split_last()?;
    let EffectfulOp::Jump { args, .. } = last else {
        return None;
    };
    let next: Vec<ClassId> = args.class_ids().collect();
    let scalars = 0..params.accumulators;
    let named = |values: &[ClassId]| -> BTreeMap<ClassId, ClassId> {
        let names = params.classes[scalars.clone()].iter().copied();
        names.zip(values.iter().copied()).collect()
    };
    let mut first = Round::new(named(&now));
    let second: Option<Vec<ClassId>> = scalars
        .clone()
        .map(|i| rebuild_at_entry(egraph, next[i], &first.names, defined, &mut first.memo))
        .collect();
    let second = Round::new(named(&second?));
    let vectors = params.accumulators..params.types.len();
    let both = vectors
        .clone()
        .map(|i| (egraph.find_immutable(params.classes[i]), Some(now[i])))
        .collect();
    let mut widened = Widened {
        defined,
        in_a_row,
        rounds: [first, second],
        both,
    };
    for op in work {
        widened.effect(egraph, op, ops)?;
    }
    let mut after = Vec::with_capacity(now.len());
    for i in scalars {
        after.push(widened.in_round(egraph, 1, next[i])?);
    }
    for i in vectors {
        let mut moved = widened.in_both(egraph, next[i])?;
        if params.induction == Some(i) {
            // Each half has moved by one round, and is due two.
            let Op::Pure(PureOp::Vec(VecOp::Add(lanes))) = single_node(egraph, next[i])?.op else {
                return None;
            };
            let node = single_node(egraph, next[i])?.clone();
            let param = egraph.find_immutable(params.classes[i]);
            let step = node
                .children
                .iter()
                .find(|&&c| egraph.find_immutable(c) != param)?;
            let step = widened.in_both(egraph, *step)?;
            moved = Translator::vec(egraph, VecOp::Add(lanes), &[moved, step]);
        }
        after.push(moved);
    }
    Some(after)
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
