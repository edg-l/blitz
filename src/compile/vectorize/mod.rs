//! Counted loops done a vector at a time.
//!
//! One shape, which the byte copy and the byte fill are both cases of: a loop
//! whose body is a straight line, or has branches [`flatten`] can take, whose only effects are loads
//! and stores `a[i] = f(...)` stepping a whole number of elements, and where
//! every `f` is built from the counter, values the loop does not change,
//! constants and those loads. Each store becomes a store of sixteen bytes, its value the same
//! expression over lanes ([`Translator`]): the counter is an induction vector,
//! an invariant is splatted, an operation is its lane-wise `VecOp`. Which
//! instructions compute that is left to the e-graph -- a multiply by a constant
//! becomes shifts and adds there, a splat a short shuffle chain -- so this pass
//! decides only *whether* the loop can be done in lanes.
//!
//! # Reductions
//!
//! A header parameter updated `p = p op g`, with `op` an add, and, or or xor,
//! is accumulated in a vector of partial results that starts at `op`'s
//! identity and is folded once on the way out ([`Reduction`]). A step masked
//! by a constant that commutes with `op` is one too: `(p + g) & 0xFFFF` is a
//! sum modulo 2^16, and the mask is applied once, to the folded total. A sum
//! of narrower elements is summed into wider lanes by the instruction for it:
//! `psadbw` for bytes, `pmaddwd` for sign-extended 16-bit values.
//!
//! # Records
//!
//! Accesses to one base at one stride whose offsets fit inside the stride are
//! fields of one record ([`Group`]): `recs[i].a` and `recs[i].total` with a
//! 16-byte `Rec`, or `a[2*i]` alone. Four records are four whole vectors, split
//! into one vector per field by even and odd lane picks and joined back the
//! same way when every field is stored; a store to only some fields writes
//! each lane to its own record. A unit-stride access is a record of one field.
//!
//! Whether the loads and stores may run a vector's worth of iterations at once
//! is one rule, [`overlap_checks`]: the vector body keeps the scalar body's
//! effect order, and no access may need what a later access in the body did in
//! an earlier iteration of the same vector.
//!
//! # Computing in the store's width
//!
//! A store keeps only its element's low bits, and the operations accepted here
//! -- add, sub, mul, and, or, xor, a left shift, truncation and extension from
//! at least that width -- are the ones whose low bits depend only on their
//! operands' low bits. So `bytes[i] = (i * 17 + seed) & 255` is computed in
//! byte lanes from the start, sixteen per instruction, and no lane is ever
//! widened or narrowed. A right shift lets high bits reach low ones, so it takes a
//! value exactly a lane wide, or extended from one that is. Any other is computed in
//! lanes twice as wide and packed ([`widen`]). A division refuses the loop.
//!
//! Floats are computed in lanes of their own type, those of 64 bits a pair of vectors at a
//! time where the loop makes them from 32-bit integers ([`halves`]), each operation the one the scalar loop
//! makes, so every element rounds the same. A sum of floats across iterations stays
//! scalar, since another order would round it differently.
//!
//! 64-bit integers beside 32-bit lanes are a pair of vectors too, loaded, extended from 32
//! bits, added, subtracted and combined bit by bit.
//!
//! A load from an address the loop does not move is read once and splatted.
//!
//! # Branches
//!
//! An `if` whose arms only compute is a choice every lane makes for itself: both
//! arms run and a compare mask picks. [`flatten`] says such a body as one
//! straight line with a `Select` for each choice, and a reduction one arm steps
//! and the other leaves alone combines the identity there. A store one arm makes puts
//! back what the element held in the other lanes. A comparison reads
//! whole values rather than low bits, so the values compared must be a lane
//! wide, or extended from one that is.
//!
//! # The rewrite leaves the original loop alone
//!
//! A vector loop is spliced in front of it and the scalar one runs whatever is
//! left:
//!
//! ```text
//! vec_end = init + ((limit - init) / L) * L      // L lanes per vector
//!
//! preheader:  jump vec_header(..., init, ..., ind0)
//! vec_header: branch Slt (vec_i < vec_end) -> vec_body / header(..., vec_i, ...)
//! vec_body:   store V128 [a + vec_i * size], f(lanes)
//!             jump vec_header(..., vec_i + L, ..., ind + splat(L))
//! ```
//!
//! `ind` is the induction vector `{i, i+1, ..., i+L-1}`, a `V128` parameter of
//! the vector header alone, built once from constants and stepped by one add.
//! The **scalar tail is free**: the original header still tests `i < limit`
//! and receives `vec_end`. A trip count **below a vector** needs no case:
//! `vec_end == init` and control falls into the untouched loop. A limit or a
//! start only the running program knows is a value in place of the constant, and
//! an unsigned or `!=` test keeps its own order:
//! see [`Counter::vector_bound`] for the test the vector loop then makes. There is **no
//! over-read**: the last vector iteration ends where the scalar loop would
//! have stepped past it. A record whose highest field is not its last reads
//! those fields in the record after, so for one the vector loop leaves the
//! last iteration to the scalar loop, whose accesses bound what it read.
//!
//! # Strides no shuffle covers
//!
//! Every third element, or one field of a record of five, is read a lane at a time and
//! the lanes joined, which is still about twice as fast as the scalar loop.
//!
//! # Pointers that may overlap
//!
//! Two pointers a caller passed may name one array, and then a vector's worth of
//! iterations at a time can load what an earlier one was about to store. How far
//! apart they are settles it, so the preheader asks ([`OverlapCheck`]) and picks
//! between the vector loop's bound and one its first test fails. Two that step differently
//! have no one distance, and are asked whether the bytes they reach are apart ([`ranges`]). The scalar loop
//! is there already, which leaves no second version of anything to emit.
//!
//! # A loop holding a loop
//!
//! A loop with one inner loop is done a vector of *outer* iterations at a
//! time instead, in `outer`: the inner loop's counter stays scalar and what
//! varies with the outer counter is carried in lanes.
//!
//! # Why it runs before LICM
//!
//! A splat of an invariant is loop-invariant work that belongs in the
//! preheader, and running first is what lets LICM put it there.

use std::cell::LazyCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::ir::call_conv::CallConv;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{FloatLanes, Lanes};

use super::cfg::predecessor_indices;
use super::dependence::{Access, OverlapCheck, overlap_checks};
use super::indvar::{
    InductionVar, Linear, bounded_induction_vars, header_edges, induction_vars, is_invariant,
    linear_form, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

mod flatten;
mod group;
mod halves;
mod outer;
mod ranges;
mod reduce;
mod repeat;
mod splice;
mod translate;
mod widen;
mod ymm;

use flatten::{Body, Frame, Joins, body_of};
use group::{Group, group_moves, groups_of};
use halves::{converts, takes_a_pair};
use ranges::{MAX_RANGE_CHECKS, RangeCheck, apart_in};
use reduce::{Reduction, ReductionKind, reductions_of};
use repeat::WideTest;
use splice::{Spliced, splice};

/// What came of a loop that has the shape.
enum Outcome {
    /// The vector loops made, and what was done, for the trace.
    Done(Vec<BlockId>, String),
    /// Left as it is: it needs loads made a lane at a time, and the loop around it may
    /// do without them.
    NeedsGather,
}

/// Vectorize every loop that has the shape. Returns how many were.
pub(super) fn run_vectorize(func: &mut Function, egraph: &mut EGraph) -> usize {
    let trace = crate::trace::enabled_for("vectorize", &func.name);
    let mut count = 0usize;

    // Innermost first: `detect_loops` orders headers by RPO position, so a
    // nested loop's header follows the one containing it. The loops are
    // re-detected when a block was added inside another loop -- a rewrite adds two,
    // and `header_edges` can insert a preheader before the loop is refused -- and
    // only then, since nothing else here changes a block.
    //
    // A loop that has to gather its lanes waits until every other one has had its turn.
    // Down a matrix column the loop around it reads whole vectors, and a loop is only
    // vectorized over its inner one while that is still scalar.
    let mut done = BTreeSet::new();
    let mut waiting = BTreeSet::new();
    let mut may_gather = false;
    let mut loops = detect_loops(func);
    if loops.is_empty() {
        return 0;
    }
    // The loops made here step an index and leave the addresses it is added to as they are, so
    // what is known of those holds to the end.
    let frame = Frame::of(func, egraph);
    loop {
        let next = loops.iter().rev().find(|l| {
            let id = func.blocks[l.header_idx].id;
            !done.contains(&id) && waiting.contains(&id) == may_gather
        });
        let Some(loop_info) = next.cloned() else {
            if may_gather || waiting.is_empty() {
                break;
            }
            may_gather = true;
            loops = detect_loops(func);
            continue;
        };
        let header_id = func.blocks[loop_info.header_idx].id;
        let blocks_before = func.blocks.len();
        let holds_a_loop = loops.iter().any(|l| {
            l.header_idx != loop_info.header_idx && loop_info.body.contains(&l.header_idx)
        });
        let done_how = if holds_a_loop {
            outer::vectorize_outer(func, egraph, &loop_info, &loops, &frame.alias)
                .map(|(headers, how)| Outcome::Done(headers, how))
        } else {
            vectorize_loop(func, egraph, &loop_info, &frame, may_gather)
        };
        if matches!(done_how, Ok(Outcome::NeedsGather)) {
            waiting.insert(header_id);
        } else {
            done.insert(header_id);
        }
        match done_how {
            Ok(Outcome::NeedsGather) => {}
            Ok(Outcome::Done(vec_headers, done_how)) => {
                // The vector loops it made are loops too, and already done.
                done.extend(vec_headers);
                if holds_a_loop {
                    // The scalar nest is what is left over, and mostly runs nothing.
                    let inside = loops
                        .iter()
                        .filter(|l| loop_info.body.contains(&l.header_idx));
                    done.extend(inside.map(|l| func.blocks[l.header_idx].id));
                    crate::trace::fired("vec-outer");
                }
                count += 1;
                if trace {
                    eprintln!("[vectorize] fn={}: {done_how}", func.name);
                }
            }
            Err(why) => {
                if trace {
                    eprintln!(
                        "[vectorize] fn={}: b{} not vectorized: {why}",
                        func.name, header_id
                    );
                }
            }
        }
        // What was added is inside every loop around this one and in front of no other.
        // Where none is around it, the loops still to come are as they were found.
        let around = |l: &LoopInfo| {
            l.header_idx != loop_info.header_idx && l.body.contains(&loop_info.header_idx)
        };
        if func.blocks.len() != blocks_before && loops.iter().any(around) {
            loops = detect_loops(func);
        }
    }
    count
}

/// The fewest vectors a loop that keeps a position has to have. Folding the lanes into one
/// position costs what about 14 scalar rounds do. A loop of unknown length asks for as many
/// when it runs ([`repeat::skip_when_short`]).
const MIN_VECTORS_FOR_POSITION: i64 = 4;

/// The most a counter may step by.
const MAX_STEP: i64 = 8;

/// The loop's counter: the one header parameter that moves, by one either
/// way or by a few upwards, tested against a value the loop does not change.
///
/// The others are carried, not counted -- a bound, a base, an invariant. The
/// vector loop takes the same parameter list so it can hand every one of them
/// back on the way into the scalar loop.
struct Counter {
    class: ClassId,
    ty: Type,
    /// Which header parameter it is.
    param_idx: usize,
    /// What the preheader enters with.
    init: End,
    limit: End,
    order: Order,
    /// Whether the loop also runs for the limit itself: `<=` and `>=`.
    inclusive: bool,
    /// `-1`, or `1` to [`MAX_STEP`].
    step: i64,
}

/// How the loop's test compares the counter with the limit. Two constant ends are
/// `Signed`, whatever the test, where that says the same.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Signed,
    Unsigned,
    /// `i != limit`, which stops on the limit and nowhere else.
    NotEqual,
}

/// Where a counter starts or stops.
#[derive(Clone, Copy)]
enum End {
    Const(i64),
    Value(ClassId),
}

impl End {
    fn of(egraph: &EGraph, c: ClassId) -> End {
        match egraph.get_constant(c) {
            Some((k, _)) => End::Const(k),
            None => End::Value(egraph.unionfind.find_immutable(c)),
        }
    }
}

/// What the vector loop compares its counter with.
enum VecBound {
    Const(i64),
    /// `max(limit, floor) - reach` in the counter's order, for a limit known only
    /// when the loop runs.
    Below {
        limit: ClassId,
        floor: i64,
        reach: i64,
    },
    /// `init` plus the whole vectors between it and the limit, for a loop that
    /// stops on its limit alone.
    WholeVectors {
        per_vector: i64,
    },
}

impl Counter {
    /// The elements the loop visits, as `lo..hi`, in whichever order, when
    /// both ends are constants. `None` too where they are so far apart, or so near the end of
    /// the type, that their distance does not fit.
    fn range(&self) -> Option<(i64, i64)> {
        let (End::Const(init), End::Const(limit)) = (self.init, self.limit) else {
            return None;
        };
        let inclusive = i64::from(self.inclusive);
        let (lo, hi) = if self.step > 0 {
            (init, limit.checked_add(inclusive)?)
        } else {
            (limit.checked_add(1 - inclusive)?, init.checked_add(1)?)
        };
        hi.checked_sub(lo)?.checked_add(self.step.abs())?;
        Some((lo, hi))
    }

    /// How many whole vectors of `per_vector` iterations a loop of constant length
    /// holds, the last iteration left out where `spare` asks for it.
    fn vectors(&self, per_vector: i64, spare: bool) -> Option<i64> {
        let (lo, hi) = self.range()?;
        let stride = self.step.abs();
        Some(((hi - lo + stride - 1) / stride - i64::from(spare)) / per_vector)
    }

    /// The vector loop's own test, `counter cc bound`. It is strict whatever the
    /// scalar loop's is, so that the end of the type is a bound nothing passes.
    fn vector_test(&self) -> CondCode {
        match (self.order, self.step > 0) {
            (Order::Signed, true) => CondCode::Slt,
            (Order::Signed, false) => CondCode::Sgt,
            (Order::Unsigned, true) => CondCode::Ult,
            (Order::Unsigned, false) => CondCode::Ugt,
            (Order::NotEqual, _) => CondCode::Ne,
        }
    }

    /// A bound [`Counter::vector_test`] fails from the start.
    fn never(&self) -> End {
        let min = -1i64 << (self.ty.bit_width() - 1);
        match (self.order, self.step > 0) {
            (Order::Signed, true) => End::Const(min),
            (Order::Signed, false) => End::Const(!min),
            (Order::Unsigned, true) => End::Const(0),
            // All ones, the greatest unsigned value.
            (Order::Unsigned, false) => End::Const(-1),
            (Order::NotEqual, _) => self.init,
        }
    }

    /// The bound the vector loop runs while [`Counter::vector_test`] holds
    /// against, for vectors of `per_vector` iterations. With `spare` the last
    /// iteration is left to the scalar loop.
    ///
    /// Counting up, a vector at `v` covers `v..v + L*step` and runs while its
    /// last iteration passes the scalar test, `v + reach < limit` with
    /// `reach = (L - 1) * step`, or one less where the limit itself is included.
    /// Counting down (by one) it covers `v-L+1..=v` and runs while
    /// `v - reach > limit`. Either way the counter it leaves with is the scalar
    /// loop's next `i`.
    ///
    /// `limit - reach` wraps for a limit near the type's minimum, to a bound
    /// every counter is below. So the limit is raised to `floor` first: the
    /// loop's own start, whose bound the start already fails, or without a
    /// constant one the lowest limit that does not wrap. The step past a whole
    /// vector is `v + L*step`, which passes `limit` by no more than the scalar
    /// loop's own last step does.
    ///
    /// A loop that runs until it meets its limit has no order to compare in, and
    /// one whose limit is behind it goes all the way round the type. Its trip
    /// count is the distance in wrapping arithmetic either way, and rounding that
    /// down to whole vectors gives a value the vector counter lands on.
    fn vector_bound(&self, per_vector: i64, spare: bool) -> Result<VecBound, String> {
        if let Some((lo, hi)) = self.range() {
            // At least one whole vector, or the vector loop is a test nothing
            // passes.
            let stride = self.step.abs();
            let vectors = self.vectors(per_vector, spare).unwrap_or(0);
            if vectors < 1 {
                return Err("fewer iterations than one vector holds".into());
            }
            let whole = vectors * per_vector;
            return Ok(VecBound::Const(if self.step > 0 {
                lo + whole * stride
            } else {
                hi - whole + per_vector - 2
            }));
        }
        if self.order == Order::NotEqual {
            return if self.step.abs() == 1 && !spare {
                Ok(VecBound::WholeVectors { per_vector })
            } else {
                Err("a counter that may step over the limit it stops on".into())
            };
        }
        let max = !(-1i64 << (self.ty.bit_width() - 1));
        let min = match self.order {
            Order::Unsigned => 0,
            _ => !max,
        };
        let reach =
            (per_vector - 1 + i64::from(spare)) * self.step.abs() - i64::from(self.inclusive);
        match self.limit {
            End::Value(limit) if self.step > 0 => {
                let lowest = min + reach;
                let floor = match self.init {
                    End::Const(init) => init.max(lowest),
                    End::Value(_) => lowest,
                };
                Ok(VecBound::Below {
                    limit,
                    floor,
                    reach,
                })
            }
            // A constant limit with a start that is not one.
            End::Const(limit) if self.step > 0 && limit >= min + reach => {
                Ok(VecBound::Const(limit - reach))
            }
            End::Const(limit) if self.step < 0 && !spare && limit <= max - reach => {
                Ok(VecBound::Const(limit + reach))
            }
            _ => {
                Err("a limit too near the end of its type, or a runtime one counted down to".into())
            }
        }
    }

    /// How far the bound `next` is past `wide`, where the two differ by a constant and
    /// [`entry_bound`](splice::entry_bound) may put [`Counter::never`] in place of `wide`.
    ///
    /// `next` is then as far past that, where the start has to fail the test too. It does
    /// where the floors are the same: neither is then the lowest value plus its own reach,
    /// so both are the start, which is at least the reach of `wide` above the lowest value.
    fn bound_past(&self, wide: &VecBound, next: &VecBound) -> Option<i64> {
        let (
            VecBound::Below {
                limit,
                floor,
                reach: wide,
            },
            VecBound::Below {
                limit: next_limit,
                floor: next_floor,
                reach: next,
            },
        ) = (wide, next)
        else {
            return None;
        };
        ((limit, floor) == (next_limit, next_floor)).then_some(wide - next)
    }

    /// `c` over the counter, where it is the counter plus a constant, widened by a
    /// zero extension that cannot tell a wrapped sum from a whole one.
    ///
    /// An unsigned index narrower than an address wraps by definition, so unlike a
    /// sign extension this one is not read as exact on the program's word. The
    /// loop's test is what shows it: inside the body `i < n` leaves room for
    /// `i + 1` below the type's end, and a start or a limit that is a constant
    /// leaves that much room above zero.
    fn extended(&self, egraph: &EGraph, c: ClassId) -> Option<Linear> {
        let node = single_node(egraph, c)?;
        let Op::Pure(PureOp::Zext(_)) = node.op else {
            return None;
        };
        if egraph
            .class(egraph.unionfind.find_immutable(node.children[0]))
            .ty
            != self.ty
        {
            return None;
        }
        let form = linear_form(egraph, node.children[0], &mut |leaf| {
            (leaf == self.class).then(|| Linear::leaf(leaf))
        })?;
        if form.terms != BTreeMap::from([(self.class, 1)]) {
            return None;
        }
        let first = if self.step > 0 { self.init } else { self.limit };
        let after = i64::from(self.step < 0 && !self.inclusive);
        let least = match (self.order, first) {
            (_, End::Const(k)) if k >= 0 => k + after,
            (Order::Unsigned, End::Value(_)) => after,
            _ => return None,
        };
        // Going round the type is what `i != n` does when `n` is behind.
        if self.order == Order::NotEqual && !matches!(first, End::Const(0)) {
            return None;
        }
        let room = i64::from(self.step > 0 && !self.inclusive);
        (least + form.constant >= 0 && form.constant <= room).then_some(form)
    }
}

/// Everything the analysis settled, for [`splice`] to build from.
struct Plan {
    counter: Counter,
    lanes: Lanes,
    /// Iterations one vector iteration covers: one per lane.
    per_vector: i64,
    groups: Vec<Group>,
    reductions: Vec<Reduction>,
    param_steps: BTreeMap<ClassId, i64>,
    loop_defined: BTreeSet<ClassId>,
    vec_bound: VecBound,
    /// How many vectors a round of a loop in front does, and that loop's bound.
    in_front: Option<(i64, VecBound)>,
    /// The same for a loop in front that has two vectors to a register ([`ymm`]).
    in_ymm: Option<(i64, VecBound)>,
    /// Which groups a copy of the body finds loaded by the copy before it
    /// ([`repeat::shared_loads`]).
    shared: Vec<(usize, usize)>,
    /// What must not hold on entry for the vector loop to run at all.
    checks: Vec<OverlapCheck>,
    ranges: Vec<RangeCheck>,
    joins: Joins,
    /// The loads every lane makes from one address, each with its place in the body.
    uniform_loads: Vec<(usize, EffectfulOp)>,
}

/// The header's two successors, `(taken, not taken)`, when the header does
/// nothing but test: the taken one starts the body, the other leaves the loop.
fn header_test(func: &Function, loop_info: &LoopInfo) -> Result<(BlockId, BlockId), String> {
    let header = &func.blocks[loop_info.header_idx];
    if header.ops.len() != 1 {
        return Err("the header does more than test the counter".into());
    }
    let Some(EffectfulOp::Branch {
        bb_true, bb_false, ..
    }) = header.ops.last()
    else {
        return Err("the header does not end in a branch".into());
    };
    Ok((*bb_true, *bb_false))
}

/// The blocks from `from` to the jump into `to`: unconditional jumps leading
/// block by block, every block on the way in `within` and taking no
/// parameters. Anything that branches is control flow, and a store under an
/// `if` is not a store every lane makes.
fn chain(
    func: &Function,
    from: BlockId,
    to: BlockId,
    within: &BTreeSet<usize>,
) -> Result<Vec<usize>, String> {
    let mut blocks = Vec::new();
    let mut at = from;
    while at != to {
        let idx = func
            .blocks
            .iter()
            .position(|b| b.id == at)
            .ok_or("a jump to a block that does not exist")?;
        let block = &func.blocks[idx];
        if !within.contains(&idx) || blocks.contains(&idx) || !block.param_types.is_empty() {
            return Err("the body is not one straight-line chain of blocks".into());
        }
        let Some(EffectfulOp::Jump { target, .. }) = block.ops.last() else {
            return Err("the body branches".into());
        };
        blocks.push(idx);
        at = *target;
    }
    Ok(blocks)
}

/// The effects of `blocks`, in order, without their terminators.
fn effects_of(func: &Function, blocks: &[usize]) -> Vec<EffectfulOp> {
    blocks
        .iter()
        .flat_map(|&idx| {
            let ops = &func.blocks[idx].ops;
            ops[..ops.len() - 1].iter().cloned()
        })
        .collect()
}

/// Returns the loads and stores of a body, each address a linear form over the counter
/// and the values `known` accepts.
fn accesses_of(
    egraph: &EGraph,
    effects: &[EffectfulOp],
    counter: &Counter,
    known: &mut dyn FnMut(ClassId) -> bool,
) -> Vec<Access> {
    let access = |op: &EffectfulOp| {
        let (addr, ty, is_store) = match op {
            EffectfulOp::Load { addr, ty, .. } => (addr.class(), ty, false),
            EffectfulOp::Store { addr, ty, .. } => (addr.class(), ty, true),
            _ => unreachable!("`body_of` admits only loads and stores"),
        };
        Access {
            addr,
            form: linear_form(egraph, addr, &mut |leaf| {
                if known(leaf) {
                    Some(Linear::leaf(leaf))
                } else {
                    counter.extended(egraph, leaf)
                }
            }),
            bytes: i64::from(ty.bit_width() / 8),
            is_store,
        }
    };
    effects.iter().map(access).collect()
}

fn vectorize_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    frame: &Frame,
    may_gather: bool,
) -> Result<Outcome, String> {
    // The entry block has no predecessor outside the loop, so there is nowhere
    // to enter a vector loop from.
    if loop_info.header_idx == 0 {
        return Err("the loop is the entry block".into());
    }
    // Shape first: `header_edges` can insert a preheader, and that is wasted
    // on a loop refused for its body.
    body_of(func, egraph, loop_info, frame)?;
    let edges = header_edges(func, egraph, loop_info).ok_or("no single preheader")?;
    let counter = counter_of(func, egraph, loop_info, edges.preheader_idx)
        .ok_or("no counter stepped by one to a limit the loop does not change")?;
    let Body {
        effects,
        joins,
        branch_store,
    } = body_of(func, egraph, loop_info, frame)?;
    let reductions = reductions_of(func, egraph, loop_info, &joins, counter.class)?;
    let loop_defined = collect_loop_defined_classes(func, egraph, loop_info);
    let param_steps: BTreeMap<ClassId, i64> = induction_vars(func, egraph, loop_info)
        .into_iter()
        .map(|iv| (iv.class, iv.step))
        .collect();
    let iv = InductionVar {
        class: counter.class,
        param_idx: counter.param_idx,
        step: counter.step,
    };
    let mut inv_cache = HashMap::new();
    let lanes = lanes_for(&effects, &reductions, &mut |value| {
        converts(egraph, &joins, value, &mut |c| {
            !is_invariant(egraph, c, &param_steps, &loop_defined, &mut inv_cache)
        })
    })?;
    let per_vector = i64::from(lanes.count());
    let accesses = accesses_of(egraph, &effects, &counter, &mut |leaf| {
        leaf == counter.class
            || is_invariant(egraph, leaf, &param_steps, &loop_defined, &mut inv_cache)
    });

    let uniform = |at: usize| {
        matches!(&effects[at], EffectfulOp::Load { ty, .. } if Lanes::holding(ty).is_some())
            && accesses[at].per_iteration(&iv) == Some(0)
    };
    let groups = groups_of(&effects, &accesses, &iv, lanes, &uniform, true)?;
    let gathers = groups.iter().filter(|g| g.gathered).count();
    if gathers > 0 && !may_gather {
        return Ok(Outcome::NeedsGather);
    }
    if let Some(why) = groups.iter().find_map(|g| group_moves(g, &effects)) {
        return Err(why.into());
    }
    // A group that reads past its last member reads into the record after the
    // last iteration, which can be past the array: leave that iteration to the
    // scalar loop, whose own accesses then bound everything a vector read.
    let over_reads = groups.iter().any(Group::over_reads);
    let vec_bound = counter.vector_bound(per_vector, over_reads)?;
    let lane_loads = gathers * lanes.count() as usize;
    let pairs = groups.iter().filter(|g| g.pair).count();
    let per_round = effects.len() + lane_loads + pairs;
    let ops = per_round + reductions.len();
    let vectors = counter.vectors(per_vector, over_reads);
    if vectors.is_some_and(|n| n < MIN_VECTORS_FOR_POSITION)
        && reductions.iter().any(|r| r.position.is_some())
    {
        return Err("a position, which so few vectors do not pay for".into());
    }
    let in_place = vectors.map_or(1, |n| repeat::copies(n, ops));
    let in_front = |shares: bool| {
        if vectors.is_some() {
            return None;
        }
        let copies = repeat::copies_in_front(per_round, reductions.len(), shares)?;
        let bound = counter.vector_bound(copies * per_vector, over_reads);
        bound.ok().map(|bound| (copies, bound))
    };
    let mut shared = repeat::shared_loads(&groups, &accesses, &iv, per_vector);
    shared.retain(|_| in_place > 1 || in_front(true).is_some());
    let in_ymm = in_ymm_bound(func, egraph, &counter, (per_vector, over_reads), ops);
    let in_twos = !shared.is_empty() || in_ymm.is_some();
    let (in_twos, (checks, ranges)) = checks_on_entry(in_twos, |vectors| {
        let window = vectors * per_vector;
        apart_over(&accesses, &counter, &iv, window, frame, egraph)
    })?;
    if !in_twos {
        shared.clear();
    }
    let in_ymm = in_ymm.filter(|_| in_twos);
    let in_front = in_front(!shared.is_empty());
    let stores = groups
        .iter()
        .filter(|g| g.is_store)
        .map(|g| g.members.len())
        .sum::<usize>();
    let interleaved = groups
        .iter()
        .filter(|g| g.fields > 1 && !g.gathered)
        .count();
    let step = counter.step;
    let elements = match counter.range() {
        Some((lo, hi)) => format!("elements {lo}..{hi}"),
        None => "a runtime trip count".into(),
    };
    let plan = Plan {
        counter,
        lanes,
        per_vector,
        groups,
        reductions,
        param_steps,
        loop_defined,
        vec_bound,
        in_front,
        in_ymm,
        shared,
        checks,
        ranges,
        joins,
        uniform_loads: (0..effects.len())
            .filter(|&at| uniform(at))
            .map(|at| (at, effects[at].clone()))
            .collect(),
    };

    let header_id = func.blocks[loop_info.header_idx].id;
    // Read before the splice, which puts the vector counter in front of this one.
    let largest = largest_of(func, egraph, loop_info, &plan.counter);
    let spliced = splice(func, egraph, loop_info, &edges, &plan)?;
    count_shape(&plan, egraph, spliced.induction);
    if branch_store {
        crate::trace::fired("vec-branch-store");
    }
    let (vec_headers, copies) = several_a_round(
        func,
        egraph,
        (edges.preheader_idx, header_id),
        &plan,
        &spliced,
        in_place,
    );
    // Every value the vector counter takes is one the scalar counter would have
    // taken. Its own test compares it with a bound computed from the limit, which
    // shows less, and the scalar loop now starts from it.
    if let Some(largest) = largest {
        let index = plan.counter.param_idx as u32;
        for &header in &vec_headers {
            if let Some(counter) = egraph.block_param_class(header, index) {
                egraph.add_upper_bound(counter, largest);
            }
        }
    }
    Ok(Outcome::Done(
        vec_headers,
        format!(
            "b{header_id}: {copies}x {stores} store(s) and {} reduction(s) in {lanes:?} lanes, \
             {interleaved} interleaved record(s), {gathers} gathered load(s), {elements} stepping {step}{}",
            plan.reductions.len(),
            if spliced.induction {
                ", with an induction vector"
            } else {
                ""
            },
        ),
    ))
}

/// What has to hold on entry, as `apart` finds it for so many vectors, and whether that is
/// for two of them, as `in_twos` asks.
///
/// A copy that takes a load from the one before needs the stores of both to miss it, and two
/// vectors in one register load before either stores. Loops that cannot be asked that on
/// entry do neither.
fn checks_on_entry<T>(
    in_twos: bool,
    apart: impl Fn(i64) -> Result<T, String>,
) -> Result<(bool, T), String> {
    if in_twos && let Ok(checks) = apart(2) {
        return Ok((true, checks));
    }
    Ok((false, apart(1)?))
}

/// How many vectors of 16 bytes a loop in registers of 32 does a round and the bound it does
/// them to, where the processor has such registers and the loop is long enough. Its body has
/// `ops` loads, stores and totals.
fn in_ymm_bound(
    func: &Function,
    egraph: &EGraph,
    counter: &Counter,
    (per_vector, over_reads): (i64, bool),
    ops: usize,
) -> Option<(i64, VecBound)> {
    if !keeps_ymm(func, egraph) {
        return None;
    }
    let vectors = counter.vectors(per_vector, over_reads);
    let per_round = ymm::vectors_a_round(vectors, ops)?;
    let bound = counter.vector_bound(per_round * per_vector, over_reads);
    Some((per_round, bound.ok()?))
}

/// The largest value the counter is known to take inside the loop.
fn largest_of(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    counter: &Counter,
) -> Option<u64> {
    let preds = LazyCell::new(|| predecessor_indices(func));
    bounded_induction_vars(func, egraph, loop_info, &|| &preds[..])
        .into_iter()
        .find(|&(class, _)| class == counter.class)
        .map(|(_, largest)| largest)
}

/// Whether the function may have vectors of 32 bytes. In the Microsoft convention a call
/// keeps the lower halves of some registers and not the upper ones.
fn keeps_ymm(func: &Function, egraph: &EGraph) -> bool {
    let is_sysv = |conv: CallConv| conv == CallConv::SysV;
    let mut ops = func.blocks.iter().flat_map(|b| &b.ops);
    egraph.features.avx2
        && is_sysv(func.conv)
        && ops.all(|op| !matches!(op, EffectfulOp::Call { conv, .. } if !is_sysv(*conv)))
}

/// What must not hold on entry for a vector loop to run.
type Checks = (Vec<OverlapCheck>, Vec<RangeCheck>);

/// What has to hold on entry for `accesses` to run `window` iterations at a time.
fn apart_over(
    accesses: &[Access],
    counter: &Counter,
    iv: &InductionVar,
    window: i64,
    frame: &Frame,
    egraph: &EGraph,
) -> Result<Checks, String> {
    let mut ranges = Vec::new();
    let mut apart = |a: &Access, b: &Access| {
        let check = apart_in(egraph, counter, iv, a, b).filter(|_| ranges.len() < MAX_RANGE_CHECKS);
        let settled = check.is_some();
        ranges.extend(check);
        settled
    };
    let checks = overlap_checks(accesses, iv, window, &frame.alias, egraph, &mut apart)
        .map_err(|conflict| conflict.to_string())?;
    Ok((checks, ranges))
}

/// The lanes the body of a loop is said in: one vector has to cover the same rounds for
/// every store and every reduction. A 64-bit float stored beside 32-bit lanes, or computed
/// from them as `converts` says, takes two vectors.
fn lanes_for(
    effects: &[EffectfulOp],
    reductions: &[Reduction],
    converts: &mut dyn FnMut(ClassId) -> bool,
) -> Result<Lanes, String> {
    let stores: Vec<(&Type, ClassId)> = effects
        .iter()
        .filter_map(|op| match op {
            EffectfulOp::Store { ty, val, .. } => Some((ty, val.class())),
            _ => None,
        })
        .filter(|(ty, _)| Lanes::holding(ty).is_some())
        .collect();
    if stores.is_empty() && reductions.is_empty() {
        return Err("the body neither stores nor reduces".into());
    }
    let (paired, others): (Vec<_>, Vec<_>) = stores
        .into_iter()
        .partition(|(ty, _)| takes_a_pair(ty, Lanes::I32x4));
    let mut per_vectors: BTreeSet<u32> = others
        .into_iter()
        .filter_map(|(ty, _)| Lanes::holding(ty))
        .map(Lanes::count)
        .chain(reductions.iter().map(Reduction::per_vector))
        .collect();
    let narrow = Lanes::I32x4.count();
    if !paired.is_empty() && !per_vectors.contains(&narrow) {
        let converts = paired.iter().any(|&(_, value)| converts(value));
        per_vectors.insert(if converts {
            narrow
        } else {
            Lanes::I64x2.count()
        });
    }
    let [per_vector] = per_vectors.into_iter().collect::<Vec<_>>()[..] else {
        return Err(
            "stores or reductions of different widths, which no one vector step covers".into(),
        );
    };
    Ok(Lanes::ALL
        .into_iter()
        .find(|l| l.count() == per_vector)
        .expect("a count some lane width has"))
}

/// Makes the vector loop do several vectors a round, in place or by one more loop in front.
/// Returns the headers of the vector loops there are, and how many vectors the first of
/// them to run does.
fn several_a_round(
    func: &mut Function,
    egraph: &mut EGraph,
    (preheader_idx, header_id): (usize, BlockId),
    plan: &Plan,
    spliced: &Spliced,
    in_place: i64,
) -> (Vec<BlockId>, i64) {
    let mut vec_headers = vec![spliced.header];
    let test_against = |bound| WideTest {
        counter: plan.counter.param_idx,
        cc: plan.counter.vector_test(),
        bound,
    };
    if let (Some((per_round, _)), Some(bound)) = (&plan.in_ymm, spliced.ymm_bound) {
        let test = test_against(bound);
        let round = (&test, *per_round);
        if let Some(wide) = ymm::in_front(func, egraph, preheader_idx, plan, spliced, round) {
            crate::trace::fired("vec-ymm");
            vec_headers.push(wide);
            return (vec_headers, *per_round);
        }
    }
    let mut copies = in_place;
    if copies > 1 {
        if repeat::repeat(func, egraph, spliced, copies).is_some() {
            crate::trace::fired("vec-repeat");
        } else {
            copies = 1;
        }
    }
    if let (Some((per_round, _)), Some(bound)) = (&plan.in_front, spliced.wide_bound) {
        let test = test_against(bound);
        let wide = repeat::in_front(func, egraph, preheader_idx, spliced, &test, *per_round);
        if let Some(wide) = wide {
            crate::trace::fired("vec-repeat-runtime");
            if plan.reductions.iter().any(|r| r.position.is_some()) {
                let loops = (header_id, wide);
                repeat::skip_when_short(func, egraph, preheader_idx, loops, &test);
            }
            vec_headers.push(wide);
            copies = *per_round;
        }
    }
    (vec_headers, copies)
}

fn stores_floats(groups: &[Group], egraph: &EGraph) -> bool {
    let float = |c| {
        let class = egraph.unionfind.find_immutable(c);
        FloatLanes::of(&egraph.class(class).ty).is_some()
    };
    let stores = groups.iter().filter(|g| g.is_store);
    stores.flat_map(|g| &g.members).any(|m| float(m.value))
}

/// Records which of the vectorizer's cases a loop was, for `BLITZ_DEBUG=fired`.
fn count_shape(plan: &Plan, egraph: &EGraph, counter_in_lanes: bool) {
    let counter = &plan.counter;
    let records = |stores: bool| {
        plan.groups
            .iter()
            .any(|g| g.is_store == stores && g.fields > 1 && !g.gathered)
    };
    let reduces = |f: &dyn Fn(&Reduction) -> bool| plan.reductions.iter().any(f);
    let adds = |r: &Reduction| r.combine == reduce::Combine::Add;
    let picks = |r: &Reduction| matches!(r.combine, reduce::Combine::Pick(_));
    let cases = [
        ("vec-constant-length", counter.range().is_some()),
        ("vec-shared-load", !plan.shared.is_empty()),
        ("vec-overlap-check", !plan.checks.is_empty()),
        ("vec-range-check", !plan.ranges.is_empty()),
        ("vec-runtime-end", matches!(counter.limit, End::Value(_))),
        ("vec-runtime-start", matches!(counter.init, End::Value(_))),
        ("vec-count-down", counter.step < 0),
        ("vec-stride-2", counter.step == 2),
        ("vec-stride-wide", counter.step > 2),
        ("vec-gather", plan.groups.iter().any(|g| g.gathered)),
        ("vec-unsigned-test", counter.order == Order::Unsigned),
        ("vec-until-equal", counter.order == Order::NotEqual),
        ("vec-counter-in-lanes", counter_in_lanes),
        ("vec-store", plan.groups.iter().any(|g| g.is_store)),
        (
            "vec-sum",
            reduces(&|r| adds(r) && matches!(r.kind, ReductionKind::Lanes(_))),
        ),
        (
            "vec-sum-bytes",
            reduces(&|r| matches!(r.kind, ReductionKind::Bytes)),
        ),
        (
            "vec-sum-words",
            reduces(&|r| matches!(r.kind, ReductionKind::Words)),
        ),
        ("vec-bitwise", reduces(&|r| !adds(r) && !picks(r))),
        ("vec-min-max", reduces(&picks)),
        ("vec-position", reduces(&|r| r.position.is_some())),
        ("vec-masked", reduces(&|r| r.mask.is_some())),
        ("vec-branches", !plan.joins.is_empty()),
        ("vec-floats", stores_floats(&plan.groups, egraph)),
        ("vec-uniform-load", !plan.uniform_loads.is_empty()),
        ("vec-records-load", records(false)),
        ("vec-records-store", records(true)),
    ];
    for (name, _) in cases.iter().filter(|(_, is)| *is) {
        crate::trace::fired(name);
    }
}

/// The single header parameter the loop counts on, with where it starts and
/// stops.
fn counter_of(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    preheader_idx: usize,
) -> Option<Counter> {
    let header = &func.blocks[loop_info.header_idx];

    // One parameter moves by a constant. The rest are carried unchanged, or
    // are sums `reductions_of` accounts for.
    let ivs = induction_vars(func, egraph, loop_info);
    if ivs.iter().filter(|iv| iv.step != 0).count() != 1 {
        return None;
    }
    let iv = ivs
        .iter()
        .find(|iv| iv.step == -1 || (1..=MAX_STEP).contains(&iv.step))?;
    let param_idx = iv.param_idx;
    let ty = header.param_types[param_idx].clone();
    // The counter against a limit, with the body on the taken side.
    let EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        true_args,
        false_args,
        ..
    } = header.ops.last()?
    else {
        return None;
    };
    // The test holds on the way into the loop and fails on the way out, which
    // is what makes `limit` below the end of the range rather than the start.
    let body_idx = func.blocks.iter().position(|b| b.id == *bb_true)?;
    if !loop_info.body.contains(&body_idx)
        || loop_info
            .body
            .iter()
            .any(|&i| func.blocks[i].id == *bb_false)
    {
        return None;
    }
    // A block the header passes arguments to has parameters of its own, which
    // the vector loop's own exit edge would then have to supply.
    if true_args.class_ids().count() != 0 || false_args.class_ids().count() != 0 {
        return None;
    }

    let node = single_node(egraph, cond.class())?;
    if node.op != Op::Pure(PureOp::Icmp(*cc)) {
        return None;
    }
    // `limit > i` is `i < limit`.
    let find = |c| egraph.unionfind.find_immutable(c);
    let (keep_going, limit) = if find(node.children[0]) == iv.class {
        (*cc, node.children[1])
    } else if find(node.children[1]) == iv.class {
        (cc.swapped()?, node.children[0])
    } else {
        return None;
    };
    let (mut order, inclusive) = match (keep_going, iv.step > 0) {
        (CondCode::Slt, true) | (CondCode::Sgt, false) => (Order::Signed, false),
        (CondCode::Sle, true) | (CondCode::Sge, false) => (Order::Signed, true),
        (CondCode::Ult, true) | (CondCode::Ugt, false) => (Order::Unsigned, false),
        (CondCode::Ule, true) | (CondCode::Uge, false) => (Order::Unsigned, true),
        (CondCode::Ne, _) => (Order::NotEqual, false),
        _ => return None,
    };
    let limit = End::of(egraph, limit);
    if let End::Value(limit) = limit {
        let loop_defined = collect_loop_defined_classes(func, egraph, loop_info);
        let steps = ivs.iter().map(|iv| (iv.class, iv.step)).collect();
        if !is_invariant(egraph, limit, &steps, &loop_defined, &mut HashMap::new()) {
            return None;
        }
    }
    // The value the loop starts at, which fixes where the vector iterations end.
    let init_class = match func.blocks[preheader_idx].ops.last()? {
        EffectfulOp::Jump { args, .. } => args.class_ids().nth(param_idx)?,
        _ => return None,
    };
    let init = End::of(egraph, init_class);

    let (min, max) = (
        -1i64 << (ty.bit_width() - 1),
        !(-1i64 << (ty.bit_width() - 1)),
    );
    // A constant is held sign-extended, so a negative one is the upper half of an
    // unsigned type.
    let in_upper_half = |end| matches!(end, End::Const(k) if k < 0);
    if order == Order::Unsigned && (in_upper_half(init) || in_upper_half(limit)) {
        return None;
    }
    if let (End::Const(from), End::Const(to)) = (init, limit) {
        // The distance the counter goes, which a counter that has to meet its
        // limit covers in whole steps.
        let distance = i128::from(to) - i128::from(from);
        let step = i128::from(iv.step);
        // The bounds below are worked out in 64 bits, a step and a vector past
        // either end.
        if distance.unsigned_abs() > i64::MAX as u128 / 2 {
            return None;
        }
        if order == Order::NotEqual && (distance % step != 0 || distance / step <= 0) {
            return None;
        }
        // The value the test fails for. A counter that steps past the end of its type
        // first has none that is a constant of the type, and `i <= MAX` has none at all.
        let past = distance + if inclusive { step.signum() } else { 0 };
        let rounds = (past + step - step.signum()) / step;
        if !(i128::from(min)..=i128::from(max)).contains(&(i128::from(from) + rounds * step)) {
            return None;
        }
        order = Order::Signed;
    }

    Some(Counter {
        class: iv.class,
        ty,
        param_idx,
        init,
        limit,
        order,
        inclusive,
        step: iv.step,
    })
}
