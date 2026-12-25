//! More than one vector per test of the counter.
//!
//! ```text
//! H(v): if v < bound goto B else X       H(v): if v < bound goto B else X
//! B: work(v)                         =>  B: work(v); work(v + 4); work(v + 8); work(v + 12)
//!    jump H(v + 4)                          jump H(v + 16)
//! ```
//!
//! A vector body is often shorter than the test and the jump around it are slow. Where the
//! number of vectors is a constant the copies divide, the loop's own body is repeated: the
//! test then skips no round it would have caught. Where only the running program knows the
//! number, a second loop that does several vectors a round goes in front, and the loop of
//! one vector does what that leaves over.
//!
//! A largest or smallest is found among the copies' values first and combined into the total
//! once a round, since the next round waits for the total alone. `compile::reassociate` does
//! the same for a sum, where the wait is what limits the loop. It cannot see that a compare
//! and a blend are one operation.
//!
//! Where two loads are one vector apart, as `a[i - 1]` and `a[i + 1]` of doubles are, a copy
//! takes the first from what the copy before it loaded for the second ([`shared_loads`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::compile::copy_loop::{MAX_COPIED_OPS, definitions, name_results, rebuild_op};
use crate::compile::dependence::Access;
use crate::compile::indvar::{InductionVar, rebuild_at_entry};
use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::Lanes;

use super::group::Group;
use super::reduce::Combine;
use super::splice::{Spliced, block_params, enter_instead};

/// The most vectors done per test. Eight gain another 1% to 4% on short bodies and cost 15%
/// where a body's constants no longer fit in the registers.
const MAX_COPIES: i64 = 4;

/// The loads and stores a loop of unknown length may do per vector for another loop to go in
/// front of it when it carries no total. The copies then save the test and the jump alone:
/// 9% of a body of two, and nothing measurable of one of five.
const MAX_SHORT_BODY: usize = 2;

/// The vectors a round of a longer body whose copies share a load.
const SHARING_COPIES: i64 = 2;

/// Returns how many copies a loop of `vectors` whole vectors takes, each of `ops`
/// operations, or 1. The copies divide the loop, leave it at least two rounds and hold no
/// more than [`MAX_COPIED_OPS`].
pub(super) fn copies(vectors: i64, ops: usize) -> i64 {
    let fits =
        |n: &i64| vectors % n == 0 && vectors >= 2 * n && ops * (*n as usize) <= MAX_COPIED_OPS;
    [MAX_COPIES, MAX_COPIES / 2]
        .into_iter()
        .find(fits)
        .unwrap_or(1)
}

/// Returns how many vectors a round a loop in front of one of unknown length does, or `None`
/// where it is not worth its bytes. A vector takes `accesses` loads and stores and is
/// combined into `totals` totals. `shares` says that a copy finds one of its loads done.
pub(super) fn copies_in_front(accesses: usize, totals: usize, shares: bool) -> Option<i64> {
    let fits = |copies: &i64| (accesses + totals) * *copies as usize <= MAX_COPIED_OPS;
    let many = (totals > 0 || accesses <= MAX_SHORT_BODY).then_some(MAX_COPIES);
    let sharing = shares.then_some(SHARING_COPIES);
    many.filter(fits).or(sharing.filter(fits))
}

/// Returns the pairs of `groups` of which the first loads, in one vector iteration, what the
/// second loaded in the one before.
///
/// The first comes before every store of the body. Nothing but the stores of the iteration
/// before is then between the two, and [`overlap_checks`] over both iterations has those
/// miss it.
///
/// [`overlap_checks`]: crate::compile::dependence::overlap_checks
pub(super) fn shared_loads(
    groups: &[Group],
    accesses: &[Access],
    iv: &InductionVar,
    per_vector: i64,
) -> Vec<(usize, usize)> {
    let whole_load = |g: &Group| !g.is_store && !g.gathered && !g.pair && g.fields == 1;
    let loads = |(at, g): (usize, &Group)| whole_load(g).then(|| (at, g.position()));
    let loads: Vec<(usize, usize)> = groups.iter().enumerate().filter_map(loads).collect();
    let first_store = accesses.iter().position(|a| a.is_store);
    let one_vector_on = |a: &Access, b: &Access| {
        let ahead = b.form.as_ref()?.minus(a.form.as_ref()?)?;
        let moved = a.per_iteration(iv)?.checked_mul(per_vector)?;
        Some(moved != 0 && ahead.terms.is_empty() && ahead.constant == moved)
    };
    let mut shared = Vec::new();
    for &(first, at) in &loads {
        if first_store.is_some_and(|store| store < at) {
            continue;
        }
        let same =
            |&&(_, b): &&(usize, usize)| one_vector_on(&accesses[at], &accesses[b]) == Some(true);
        if let Some(&(second, _)) = loads.iter().find(same) {
            shared.push((first, second));
        }
    }
    shared
}

/// A largest or smallest the vector loop carries.
pub(super) struct Extreme {
    /// Which parameter of the vector header it is.
    pub(super) param: usize,
    pub(super) combine: Combine,
    pub(super) lanes: Lanes,
    /// What one vector combines into it.
    pub(super) addend: ClassId,
    /// The vector header's parameter for its positions, and those of the addend.
    pub(super) position: Option<(usize, ClassId)>,
}

/// Values in lanes, and where the loop found them if it keeps that.
pub(super) type Found = (ClassId, Option<ClassId>);

impl Extreme {
    /// The better of `a` and `b` lane by lane, and `a`, the earlier, where they are equal.
    pub(super) fn better(&self, egraph: &mut EGraph, a: Found, b: Found) -> Found {
        if let (Some(at_a), Some(at_b)) = (a.1, b.1) {
            let (a, b) = ((a.0, at_a), (b.0, at_b));
            let (value, at) = self.combine.with_positions(egraph, self.lanes, a, b);
            return (value, Some(at));
        }
        (self.combine.in_lanes(egraph, self.lanes, a.0, b.0), None)
    }
}

/// The test of the loop that goes in front.
pub(super) struct WideTest {
    /// Which header parameter is the counter.
    pub(super) counter: usize,
    pub(super) cc: CondCode,
    pub(super) bound: ClassId,
}

/// A vector loop of a header that tests and one block of work.
struct Round<'a> {
    header: BlockId,
    types: Vec<Type>,
    body_idx: usize,
    body: BasicBlock,
    /// What the header and the body define.
    defined: BTreeSet<ClassId>,
    extremes: &'a [Extreme],
    /// Two loaded values of the body, the first of which is the second of the round before.
    shared: &'a [(ClassId, ClassId)],
}

impl<'a> Round<'a> {
    fn of(func: &Function, egraph: &EGraph, spliced: &'a Spliced) -> Option<Self> {
        let header = spliced.header;
        let at = |id| func.blocks.iter().position(|b| b.id == id);
        let header_idx = at(header)?;
        let Some(EffectfulOp::Branch { bb_true, .. }) = func.blocks[header_idx].ops.last() else {
            return None;
        };
        let body_idx = at(*bb_true)?;
        Some(Self {
            header,
            types: func.blocks[header_idx].param_types.clone(),
            body_idx,
            body: func.blocks[body_idx].clone(),
            defined: definitions(func, egraph, &BTreeSet::from([header_idx, body_idx]))?,
            extremes: &spliced.extremes,
            shared: &spliced.shared,
        })
    }

    /// The work of `copies` rounds that start from the header values `params`, and the
    /// header values after them.
    fn repeated(
        &self,
        egraph: &mut EGraph,
        params: &[ClassId],
        copies: i64,
    ) -> Option<(Vec<EffectfulOp>, Vec<ClassId>)> {
        let (last, work) = self.body.ops.split_last()?;
        let mut ops = Vec::new();
        let mut now = params.to_vec();
        let mut addends: Vec<Option<Found>> = vec![None; self.extremes.len()];
        let mut uid = egraph.fresh_effect_uid();
        let mut before: Option<BTreeMap<ClassId, ClassId>> = None;
        for _ in 0..copies {
            let mut names: BTreeMap<ClassId, ClassId> = BTreeMap::new();
            for (i, &value) in now.iter().enumerate() {
                if let Some(param) = egraph.block_param_class(self.header, i as u32) {
                    names.insert(param, egraph.find_immutable(value));
                }
            }
            name_results(egraph, &self.body, &mut uid, &mut names);
            let mut loaded = BTreeSet::new();
            if let Some(before) = &before {
                for (first, second) in self.shared {
                    names.insert(*first, before[second]);
                    loaded.insert(*first);
                }
            }
            let mut memo = HashMap::new();
            let mut rebuild = |egraph: &mut EGraph, c| {
                rebuild_at_entry(egraph, c, &names, &self.defined, &mut memo)
            };
            for op in work {
                if let EffectfulOp::Load { result, .. } = op
                    && loaded.contains(&egraph.find_immutable(result.class()))
                {
                    continue;
                }
                let mut op = op.clone();
                rebuild_op(egraph, &mut op, &mut rebuild)?;
                ops.push(op);
            }
            for (extreme, joined) in self.extremes.iter().zip(&mut addends) {
                let value = rebuild(egraph, extreme.addend)?;
                let at = match extreme.position {
                    Some((_, at)) => Some(rebuild(egraph, at)?),
                    None => None,
                };
                *joined = Some(match *joined {
                    Some(so_far) => extreme.better(egraph, so_far, (value, at)),
                    None => (value, at),
                });
            }
            let mut end = last.clone();
            rebuild_op(egraph, &mut end, &mut rebuild)?;
            let EffectfulOp::Jump { args, .. } = &end else {
                return None;
            };
            now = args.class_ids().collect();
            before = Some(names);
        }
        for (extreme, addend) in self.extremes.iter().zip(addends) {
            let place = extreme.position.map(|(param, _)| param);
            let start = (params[extreme.param], place.map(|param| params[param]));
            let (value, at) = extreme.better(egraph, start, addend?);
            now[extreme.param] = value;
            if let (Some(param), Some(at)) = (place, at) {
                now[param] = at;
            }
        }
        Some((ops, now))
    }
}

/// Makes the vector loop `spliced` do the work of `copies` a round, or returns `None` and
/// leaves it as it is.
pub(super) fn repeat(
    func: &mut Function,
    egraph: &mut EGraph,
    spliced: &Spliced,
    copies: i64,
) -> Option<()> {
    let header = spliced.header;
    let round = Round::of(func, egraph, spliced)?;
    let params: Option<Vec<ClassId>> = (0..round.types.len())
        .map(|i| egraph.block_param_class(header, i as u32))
        .collect();
    let (mut ops, next) = round.repeated(egraph, &params?, copies)?;
    ops.push(EffectfulOp::Jump {
        target: header,
        args: TermArgs::Classes(next),
    });
    func.blocks[round.body_idx].ops = ops;
    Some(())
}

/// Puts a loop that does `copies` vectors a round between the block `preheader_idx` and the
/// vector loop `spliced`. Returns its header, or `None` where nothing was changed.
pub(super) fn in_front(
    func: &mut Function,
    egraph: &mut EGraph,
    preheader_idx: usize,
    spliced: &Spliced,
    test: &WideTest,
    copies: i64,
) -> Option<BlockId> {
    let header = spliced.header;
    let round = Round::of(func, egraph, spliced)?;
    let wide = func.fresh_block_id();
    let work = func.fresh_block_id();
    let params = block_params(egraph, wide, &round.types);
    let (mut ops, next) = round.repeated(egraph, &params, copies)?;
    enter_instead(func, preheader_idx, header, wide, Vec::new()).ok()?;
    ops.push(EffectfulOp::Jump {
        target: wide,
        args: TermArgs::Classes(next),
    });
    let cond = egraph.add_op(PureOp::Icmp(test.cc), &[params[test.counter], test.bound]);
    let mut wide_header = BasicBlock::new(wide, round.types);
    wide_header.ops.push(EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc: test.cc,
        bb_true: work,
        bb_false: header,
        true_args: TermArgs::Classes(vec![]),
        false_args: TermArgs::Classes(params),
        line: round.body.end_line(),
    });
    let mut wide_body = BasicBlock::new(work, vec![]);
    wide_body.ops = ops;
    func.blocks.push(wide_header);
    func.blocks.push(wide_body);
    Some(wide)
}

/// Enters the scalar loop at `scalar` from the block `preheader_idx`, past the vector loops,
/// where the first of them, at `wide`, would run no round.
///
/// For a loop whose way out of the vectors costs more than a few scalar rounds.
pub(super) fn skip_when_short(
    func: &mut Function,
    egraph: &mut EGraph,
    preheader_idx: usize,
    (scalar, wide): (BlockId, BlockId),
    test: &WideTest,
) {
    let arity = |id| {
        let block = func.blocks.iter().find(|b| b.id == id);
        block.expect("a loop header").param_types.len()
    };
    let scalar_arity = arity(scalar);
    let preheader = &mut func.blocks[preheader_idx];
    let line = preheader.end_line();
    let Some(EffectfulOp::Jump { target, args }) = preheader.ops.last_mut() else {
        unreachable!("the preheader enters the first vector loop");
    };
    assert_eq!(*target, wide, "the preheader enters the first vector loop");
    let entry: Vec<ClassId> = args.class_ids().collect();
    let cond = egraph.add_op(PureOp::Icmp(test.cc), &[entry[test.counter], test.bound]);
    *preheader.ops.last_mut().expect("a jump") = EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc: test.cc,
        bb_true: wide,
        bb_false: scalar,
        false_args: TermArgs::Classes(entry[..scalar_arity].to_vec()),
        true_args: TermArgs::Classes(entry),
        line,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loop_goes_in_front_for_a_total_a_short_body_or_a_shared_load() {
        assert_eq!(copies_in_front(2, 0, false), Some(4));
        assert_eq!(copies_in_front(3, 0, false), None);
        assert_eq!(copies_in_front(3, 1, false), Some(4));
        assert_eq!(copies_in_front(16, 1, false), None);
        assert_eq!(copies_in_front(2, 0, true), Some(4));
        assert_eq!(copies_in_front(3, 0, true), Some(2));
        assert_eq!(copies_in_front(16, 1, true), Some(2));
        assert_eq!(copies_in_front(33, 0, true), None);
    }

    #[test]
    fn the_copies_divide_the_loop_and_leave_it_a_loop() {
        assert_eq!(copies(128, 2), 4);
        assert_eq!(copies(8, 2), 4);
        assert_eq!(copies(4, 2), 2);
        assert_eq!(copies(6, 2), 2);
        assert_eq!(copies(7, 2), 1);
        assert_eq!(copies(2, 2), 1);
        assert_eq!(copies(128, 17), 2);
        assert_eq!(copies(128, 33), 1);
    }
}
