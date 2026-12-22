//! Counted loops done a vector at a time.
//!
//! One shape, which the byte copy and the byte fill are both cases of: a loop
//! whose body is a straight-line chain of blocks, whose only effects are loads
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
//! is one rule, [`window_conflict`]: the vector body keeps the scalar body's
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
//! widened or narrowed. A right shift or a division would let high bits reach
//! low ones, and refuses the loop.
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
//! # Pointers that may overlap
//!
//! Two pointers a caller passed may name one array, and then a vector's worth of
//! iterations at a time can load what an earlier one was about to store. How far
//! apart they are settles it, so the preheader asks ([`OverlapCheck`]) and picks
//! between the vector loop's bound and one its first test fails. The scalar loop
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

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use super::alias::AliasInfo;
use super::cfg::predecessor_indices;
use super::dependence::{Access, OverlapCheck, overlap_checks};
use super::indvar::{
    HeaderEdges, InductionVar, Linear, bounded_induction_vars, entry_values, header_edges,
    induction_vars, is_invariant, linear_form, rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

mod group;
mod outer;
mod reduce;
mod translate;

use group::{Group, group_moves, groups_of, store_effects};
use reduce::{Reduction, ReductionKind, horizontal, reductions_of};
use translate::Translator;

/// Vectorize every loop that has the shape. Returns how many were.
pub fn run_vectorize(func: &mut Function, egraph: &mut EGraph) -> usize {
    let trace = crate::trace::is_enabled("vectorize") && crate::trace::fn_matches(&func.name);
    let alias = AliasInfo::new();
    let mut count = 0usize;

    // Innermost first: `detect_loops` orders headers by RPO position, so a
    // nested loop's header follows the one containing it. The loops are
    // re-detected whenever a block was added -- a rewrite adds two, and
    // `header_edges` can insert a preheader before the loop is refused -- and
    // only then, since nothing else here changes a block.
    let mut done = BTreeSet::new();
    let mut loops = detect_loops(func);
    while let Some(loop_info) = loops
        .iter()
        .rev()
        .find(|l| !done.contains(&func.blocks[l.header_idx].id))
        .cloned()
    {
        done.insert(func.blocks[loop_info.header_idx].id);
        let blocks_before = func.blocks.len();
        let holds_a_loop = loops.iter().any(|l| {
            l.header_idx != loop_info.header_idx && loop_info.body.contains(&l.header_idx)
        });
        let done_how = if holds_a_loop {
            outer::vectorize_outer(func, egraph, &loop_info, &loops, &alias)
        } else {
            vectorize_loop(func, egraph, &loop_info, &alias)
        };
        match done_how {
            Ok((vec_headers, done_how)) => {
                // The vector loops it made are loops too, and already done.
                done.extend(vec_headers);
                if holds_a_loop {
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
                        func.name, func.blocks[loop_info.header_idx].id
                    );
                }
            }
        }
        if func.blocks.len() != blocks_before {
            loops = detect_loops(func);
        }
    }
    count
}

/// The loop's counter: the one header parameter that moves, by one either
/// way or by two upwards, tested against a value the loop does not change.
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
    /// `1`, `2` or `-1`.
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
    /// both ends are constants.
    fn range(&self) -> Option<(i64, i64)> {
        let (End::Const(init), End::Const(limit)) = (self.init, self.limit) else {
            return None;
        };
        let inclusive = i64::from(self.inclusive);
        Some(if self.step > 0 {
            (init, limit + inclusive)
        } else {
            (limit + 1 - inclusive, init + 1)
        })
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
            let iterations = (hi - lo + stride - 1) / stride - i64::from(spare);
            if iterations < per_vector {
                return Err("fewer iterations than one vector holds".into());
            }
            let whole = (iterations / per_vector) * per_vector;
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
    /// What must not hold on entry for the vector loop to run at all.
    checks: Vec<OverlapCheck>,
}

/// The body's effects in the order they run, if the loop has the shape: loads
/// and stores of integers alone.
///
/// The body is a chain: from the header's taken successor, unconditional jumps
/// lead block by block back to the header, every block on the way in the loop
/// and taking no parameters, and the chain covers the whole loop. A frontend's
/// `for` is three such blocks -- test, body, increment. Anything that branches
/// is control flow inside the loop, and a store under an `if` is not a store
/// every lane makes.
fn body_of(func: &Function, loop_info: &LoopInfo) -> Result<Vec<EffectfulOp>, String> {
    let (inside, _) = header_test(func, loop_info)?;
    let header_id = func.blocks[loop_info.header_idx].id;
    let blocks = chain(func, inside, header_id, &loop_info.body)?;
    if blocks.len() + 1 != loop_info.body.len() {
        return Err("the loop has blocks off the body's chain".into());
    }
    let effects = effects_of(func, &blocks);
    for op in &effects {
        match op {
            EffectfulOp::Store { ty, .. } if Lanes::of(ty).is_none() => {
                return Err(format!("a {ty:?} store"));
            }
            EffectfulOp::Store { .. } | EffectfulOp::Load { .. } => {}
            other => return Err(format!("the body has a {other:?}")),
        }
    }
    Ok(effects)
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

fn vectorize_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    alias: &AliasInfo,
) -> Result<(Vec<BlockId>, String), String> {
    // The entry block has no predecessor outside the loop, so there is nowhere
    // to enter a vector loop from.
    if loop_info.header_idx == 0 {
        return Err("the loop is the entry block".into());
    }
    // Shape first: `header_edges` can insert a preheader, and that is wasted
    // on a loop refused for its body.
    body_of(func, loop_info)?;
    let edges = header_edges(func, egraph, loop_info).ok_or("no single preheader")?;
    let counter = counter_of(func, egraph, loop_info, edges.preheader_idx)
        .ok_or("no counter stepped by one to a limit the loop does not change")?;
    let effects = body_of(func, loop_info)?;
    let reductions = reductions_of(func, egraph, loop_info)?;
    let store_lanes: Vec<Lanes> = effects
        .iter()
        .filter_map(|op| match op {
            EffectfulOp::Store { ty, .. } => Lanes::of(ty),
            _ => None,
        })
        .collect();
    if store_lanes.is_empty() && reductions.is_empty() {
        return Err("the body neither stores nor reduces".into());
    }
    // One vector iteration has to cover the same iterations for every store
    // and every reduction, which fixes the lane width the whole body is said in.
    let per_vectors: BTreeSet<u32> = store_lanes
        .iter()
        .map(|l| l.count())
        .chain(reductions.iter().map(Reduction::per_vector))
        .collect();
    let [per_vector] = per_vectors.into_iter().collect::<Vec<_>>()[..] else {
        return Err(
            "stores or reductions of different widths, which no one vector step covers".into(),
        );
    };
    let lanes = Lanes::ALL
        .into_iter()
        .find(|l| l.count() == per_vector)
        .expect("a count some lane width has");
    let per_vector = i64::from(per_vector);

    let loop_defined = collect_loop_defined_classes(func, egraph, &loop_info.body);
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
    let accesses: Vec<Access> = effects
        .iter()
        .map(|op| {
            let (addr, ty, is_store) = match op {
                EffectfulOp::Load { addr, ty, .. } => (addr.class(), ty, false),
                EffectfulOp::Store { addr, ty, .. } => (addr.class(), ty, true),
                _ => unreachable!("`body_of` admits only loads and stores"),
            };
            Access {
                addr,
                form: linear_form(egraph, addr, &mut |leaf| {
                    let known = leaf == counter.class
                        || is_invariant(egraph, leaf, &param_steps, &loop_defined, &mut inv_cache);
                    if known {
                        Some(Linear::leaf(leaf))
                    } else {
                        counter.extended(egraph, leaf)
                    }
                }),
                bytes: i64::from(ty.bit_width() / 8),
                is_store,
            }
        })
        .collect();

    let groups = groups_of(&effects, &accesses, &iv, lanes, &|_| false)?;
    if let Some(why) = groups.iter().find_map(|g| group_moves(g, &effects)) {
        return Err(why.into());
    }
    let checks = overlap_checks(&accesses, &iv, per_vector, alias, egraph)
        .map_err(|conflict| conflict.to_string())?;

    // A group that reads past its last member reads into the record after the
    // last iteration, which can be past the array: leave that iteration to the
    // scalar loop, whose own accesses then bound everything a vector read.
    let over_reads = groups.iter().any(Group::over_reads);
    let vec_bound = counter.vector_bound(per_vector, over_reads)?;
    let stores = groups
        .iter()
        .filter(|g| g.is_store)
        .map(|g| g.members.len())
        .sum::<usize>();
    let interleaved = groups.iter().filter(|g| g.fields > 1).count();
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
        checks,
    };

    let header_id = func.blocks[loop_info.header_idx].id;
    // Read before the splice, which puts the vector counter in front of this one.
    let largest = bounded_induction_vars(func, egraph, loop_info, &predecessor_indices(func))
        .into_iter()
        .find(|&(class, _)| class == plan.counter.class)
        .map(|(_, largest)| largest);
    let (vec_header, spliced) = splice(func, egraph, loop_info, &edges, &plan)?;
    // Every value the vector counter takes is one the scalar counter would have
    // taken. Its own test compares it with a bound computed from the limit, which
    // shows less, and the scalar loop now starts from it.
    if let Some(largest) = largest
        && let Some(counter) = egraph.block_param_class(vec_header, plan.counter.param_idx as u32)
    {
        egraph.add_upper_bound(counter, largest);
    }
    count_shape(&plan, spliced);
    Ok((
        vec![vec_header],
        format!(
            "b{header_id}: {stores} store(s) and {} reduction(s) in {lanes:?} lanes, \
             {interleaved} interleaved record(s), {elements} stepping {step}{}",
            plan.reductions.len(),
            if spliced {
                ", with an induction vector"
            } else {
                ""
            },
        ),
    ))
}

/// Records which of the vectorizer's cases a loop was, for `BLITZ_DEBUG=fired`.
fn count_shape(plan: &Plan, counter_in_lanes: bool) {
    let counter = &plan.counter;
    let records = |stores: bool| {
        plan.groups
            .iter()
            .any(|g| g.is_store == stores && g.fields > 1)
    };
    let reduces = |f: &dyn Fn(&Reduction) -> bool| plan.reductions.iter().any(f);
    let adds = |r: &Reduction| r.combine == reduce::Combine::Add;
    let cases = [
        ("vec-constant-length", counter.range().is_some()),
        ("vec-overlap-check", !plan.checks.is_empty()),
        ("vec-runtime-end", matches!(counter.limit, End::Value(_))),
        ("vec-runtime-start", matches!(counter.init, End::Value(_))),
        ("vec-count-down", counter.step < 0),
        ("vec-stride-2", counter.step == 2),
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
        ("vec-bitwise", reduces(&|r| !adds(r))),
        ("vec-masked", reduces(&|r| r.mask.is_some())),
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
    let iv = ivs.iter().find(|iv| iv.step.abs() == 1 || iv.step == 2)?;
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
        let loop_defined = collect_loop_defined_classes(func, egraph, &loop_info.body);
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
        // `i <= MAX` never fails, and has no end to state.
        if inclusive && to == if iv.step > 0 { max } else { min } {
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

/// Put a vector loop between the preheader and the header. Returns the vector
/// header's id and whether it carries an induction vector.
///
/// The vector header takes the scalar header's parameters, so its exit can
/// hand every one back, then one accumulator per sum, then the induction
/// vector if any expression reads the counter. A loop with sums leaves through
/// `vec_exit`, which folds each accumulator into its scalar sum once: on the
/// exit edge itself the fold would be computed in the vector header, every
/// iteration.
#[allow(clippy::too_many_arguments)]
fn splice(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    edges: &HeaderEdges,
    plan: &Plan,
) -> Result<(BlockId, bool), String> {
    let Plan {
        ref counter,
        lanes,
        per_vector,
        ref groups,
        ref reductions,
        ref param_steps,
        ref loop_defined,
        ref vec_bound,
        ref checks,
    } = *plan;
    let header_id = func.blocks[loop_info.header_idx].id;
    let scalar_types = func.blocks[loop_info.header_idx].param_types.clone();
    let scalar_arity = scalar_types.len();
    let vec_header_id = func.fresh_block_id();
    let vec_body_id = func.fresh_block_id();
    let param = |egraph: &mut EGraph, block: BlockId, idx: usize, ty: &Type| {
        egraph.add(ENode {
            op: Op::Pure(PureOp::BlockParam(block, idx as u32, ty.clone())),
            children: smallvec![],
        })
    };

    let mut param_types = scalar_types.clone();
    param_types.extend(reductions.iter().map(|_| Type::V128));
    let mut vec_params: Vec<ClassId> = param_types
        .iter()
        .enumerate()
        .map(|(idx, ty)| param(egraph, vec_header_id, idx, ty))
        .collect();
    let constant = |egraph: &mut EGraph, v: i64, ty: &Type| {
        egraph.add(ENode {
            op: Op::Pure(PureOp::Iconst(v, ty.clone())),
            children: smallvec![],
        })
    };
    // A vector covers `L` elements from the lowest, and an address is the
    // lowest one's: the counter itself counting up, `L - 1` below it counting
    // down.
    let vec_i = vec_params[counter.param_idx];
    let lowest = if counter.step > 0 {
        vec_i
    } else {
        let back = constant(egraph, -(per_vector - 1), &counter.ty);
        egraph.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![vec_i, back],
        })
    };
    let substitution: BTreeMap<ClassId, ClassId> = (0..scalar_arity)
        .filter_map(|idx| {
            let vec = if idx == counter.param_idx {
                lowest
            } else {
                vec_params[idx]
            };
            egraph
                .block_param_class(header_id, idx as u32)
                .map(|scalar| (scalar, vec))
        })
        .collect();
    let mut loads = BTreeMap::new();
    for (k, g) in groups.iter().enumerate().filter(|(_, g)| !g.is_store) {
        for m in &g.members {
            loads.insert(egraph.unionfind.find_immutable(m.value), (k, m.field));
        }
    }
    let mut tr = Translator {
        lanes,
        counter: counter.class,
        induction_param: (vec_header_id, param_types.len() as u32),
        induction: None,
        substitution,
        uniform: BTreeSet::new(),
        groups,
        loads,
        group_fields: HashMap::new(),
        param_steps,
        loop_defined,
        invariant_cache: HashMap::new(),
        rebuild_memo: HashMap::new(),
        memo: HashMap::new(),
        effects: Vec::new(),
    };

    let vec_stores = store_effects(&mut tr, egraph, groups)?;
    // Each reduction's next accumulator: this vector's worth of the addend,
    // combined lane by lane, or summed into wider lanes first.
    let mut next_accs = Vec::new();
    for (k, r) in reductions.iter().enumerate() {
        let acc_lanes = r.acc_lanes();
        let mut addend = None;
        for t in &r.terms {
            let v = tr
                .of(egraph, t.class)
                .ok_or("a reduced value that is not lane-wise")?;
            addend = Some(match (addend, t.negated) {
                (None, false) => v,
                (None, true) => {
                    let zero = Translator::vec(egraph, VecOp::Const(0), &[]);
                    Translator::vec(egraph, VecOp::Sub(acc_lanes), &[zero, v])
                }
                (Some(a), false) => Translator::vec(egraph, r.combine.lanes(acc_lanes), &[a, v]),
                (Some(a), true) => Translator::vec(egraph, VecOp::Sub(acc_lanes), &[a, v]),
            });
        }
        let addend = addend.expect("a step combines at least one term");
        let addend = match r.kind {
            ReductionKind::Lanes(_) => addend,
            ReductionKind::Bytes => Translator::vec(egraph, VecOp::SumBytes, &[addend]),
            ReductionKind::Words => Translator::vec(egraph, VecOp::SumWordPairs, &[addend]),
        };
        let acc = vec_params[scalar_arity + k];
        next_accs.push(Translator::vec(
            egraph,
            r.combine.lanes(r.acc_lanes()),
            &[acc, addend],
        ));
    }
    let induction = tr.induction;
    if induction.is_some() && counter.step.abs() != 1 {
        return Err("a value that reads a counter stepping by more than one".into());
    }
    let entry_params = entry_values(func, egraph, loop_info, edges)
        .ok_or("the preheader does not jump to the header")?;
    let on_entry = |egraph: &mut EGraph, value| {
        rebuild_at_entry(
            egraph,
            value,
            &entry_params,
            loop_defined,
            &mut HashMap::new(),
        )
        .ok_or("a value not computable on entry to the loop")
    };
    let end = |egraph: &mut EGraph, end| match end {
        End::Const(k) => Ok(constant(egraph, k, &counter.ty)),
        End::Value(value) => on_entry(egraph, value),
    };
    let node = |egraph: &mut EGraph, op, children| {
        egraph.add(ENode {
            op: Op::Pure(op),
            children,
        })
    };
    let mut bound = match *vec_bound {
        VecBound::Const(k) => constant(egraph, k, &counter.ty),
        VecBound::Below {
            limit,
            floor,
            reach,
        } => {
            let limit = on_entry(egraph, limit)?;
            let floor = constant(egraph, floor, &counter.ty);
            let less = counter.vector_test();
            let below = node(egraph, PureOp::Icmp(less), smallvec![limit, floor]);
            let raised = node(egraph, PureOp::Select(less), smallvec![below, floor, limit]);
            let back = constant(egraph, -reach, &counter.ty);
            node(egraph, PureOp::Add, smallvec![raised, back])
        }
        VecBound::WholeVectors { per_vector } => {
            let init = end(egraph, counter.init)?;
            let limit = end(egraph, counter.limit)?;
            let whole = constant(egraph, -per_vector, &counter.ty);
            if counter.step > 0 {
                let count = node(egraph, PureOp::Sub, smallvec![limit, init]);
                let covered = node(egraph, PureOp::And, smallvec![count, whole]);
                node(egraph, PureOp::Add, smallvec![init, covered])
            } else {
                let count = node(egraph, PureOp::Sub, smallvec![init, limit]);
                let covered = node(egraph, PureOp::And, smallvec![count, whole]);
                node(egraph, PureOp::Sub, smallvec![init, covered])
            }
        }
    };
    if !checks.is_empty() {
        let never = end(egraph, counter.never())?;
        for check in checks {
            let first = on_entry(egraph, check.first)?;
            let second = on_entry(egraph, check.second)?;
            bound = unless_overlapping(egraph, check, first, second, never, bound);
        }
    }
    let mut placed = tr.effects;
    placed.extend(vec_stores);
    placed.sort_by_key(|&(key, _)| key);
    let body_ops: Vec<EffectfulOp> = placed.into_iter().map(|(_, op)| op).collect();

    // Leaving for the scalar loop when the test does not hold.
    let keep_going = counter.vector_test();
    let cond = egraph.add(ENode {
        op: Op::Pure(PureOp::Icmp(keep_going)),
        children: smallvec![vec_i, bound],
    });
    let stride = constant(egraph, counter.step * per_vector, &counter.ty);
    let next = egraph.add(ENode {
        op: Op::Pure(PureOp::Add),
        children: smallvec![vec_i, stride],
    });
    let mut back_args = vec_params.clone();
    back_args[counter.param_idx] = next;
    for (k, next_acc) in next_accs.into_iter().enumerate() {
        back_args[scalar_arity + k] = next_acc;
    }

    // Every accumulator starts at its operation's identity, and the induction vector at the first
    // vector's elements in lane order -- `{init, ..., init+L-1}` counting up,
    // `{init-L+1, ..., init}` counting down -- stepping by `L` either way.
    let mut preheader_extra: Vec<ClassId> = reductions
        .iter()
        .map(|r| Translator::vec(egraph, VecOp::Const(r.combine.identity()), &[]))
        .collect();
    if let Some(induction) = induction {
        param_types.push(Type::V128);
        // The lowest lane's distance from the counter.
        let first = if counter.step > 0 { 0 } else { 1 - per_vector };
        let start = |from: i64| {
            let bits = lanes_add(lanes, lanes.splat_bits(from), lanes.iota_bits());
            VecOp::Const(bits)
        };
        let start = match counter.init {
            End::Const(init) => Translator::vec(egraph, start(init + first), &[]),
            End::Value(init) => {
                let splat = Translator::vec(egraph, VecOp::Splat(lanes), &[init]);
                let offsets = Translator::vec(egraph, start(first), &[]);
                Translator::vec(egraph, VecOp::Add(lanes), &[splat, offsets])
            }
        };
        preheader_extra.push(start);
        let step = Translator::vec(
            egraph,
            VecOp::Const(lanes.splat_bits(counter.step * per_vector)),
            &[],
        );
        back_args.push(Translator::vec(
            egraph,
            VecOp::Add(lanes),
            &[induction, step],
        ));
        vec_params.push(induction);
    }

    let entry: Vec<ClassId> = match func.blocks[edges.preheader_idx].ops.last() {
        Some(EffectfulOp::Jump { target, args }) if *target == header_id => {
            args.class_ids().collect()
        }
        _ => return Err("the preheader does not jump to the header".into()),
    };

    // The way out: straight into the scalar loop, or through `vec_exit` to
    // fold the sums first.
    let mut new_blocks = Vec::new();
    let exit_target = if reductions.is_empty() {
        header_id
    } else {
        let vec_exit_id = func.fresh_block_id();
        let exit_params: Vec<ClassId> = param_types
            .iter()
            .enumerate()
            .map(|(idx, ty)| param(egraph, vec_exit_id, idx, ty))
            .collect();
        let mut to_scalar: Vec<ClassId> = exit_params[..scalar_arity].to_vec();
        for (k, r) in reductions.iter().enumerate() {
            let total = horizontal(
                egraph,
                r.combine,
                r.acc_lanes(),
                exit_params[scalar_arity + k],
            );
            let total = if egraph.class(total).ty == r.ty {
                total
            } else {
                egraph.add(ENode {
                    op: Op::Pure(PureOp::Trunc(r.ty.clone())),
                    children: smallvec![total],
                })
            };
            let combined = egraph.add(ENode {
                op: Op::Pure(r.combine.scalar()),
                children: smallvec![exit_params[r.param_idx], total],
            });
            let Some(mask) = r.mask else {
                to_scalar[r.param_idx] = combined;
                continue;
            };
            let masked = egraph.add(ENode {
                op: Op::Pure(PureOp::And),
                children: smallvec![combined, mask],
            });
            // The mask is a step's, and a loop that may run none leaves a start
            // the mask would change as it was. One of constant length runs some,
            // here or in the scalar loop when an overlap check fails.
            let bits = |egraph: &EGraph, c| egraph.get_constant(c).map(|(k, _)| k);
            let fits = match (bits(egraph, entry[r.param_idx]), bits(egraph, mask)) {
                (Some(start), Some(mask)) => start & mask == start,
                _ => false,
            };
            to_scalar[r.param_idx] = if counter.range().is_some() || fits {
                masked
            } else {
                let ran = egraph.add(ENode {
                    op: Op::Pure(PureOp::Icmp(CondCode::Ne)),
                    children: smallvec![exit_params[counter.param_idx], entry[counter.param_idx]],
                });
                egraph.add(ENode {
                    op: Op::Pure(PureOp::Select(CondCode::Ne)),
                    children: smallvec![ran, masked, exit_params[r.param_idx]],
                })
            };
        }
        let mut vec_exit = BasicBlock::new(vec_exit_id, param_types.clone());
        vec_exit.ops.push(EffectfulOp::Jump {
            target: header_id,
            args: TermArgs::Classes(to_scalar),
        });
        new_blocks.push(vec_exit);
        vec_exit_id
    };
    let exit_args = if reductions.is_empty() {
        vec_params[..scalar_arity].to_vec()
    } else {
        vec_params.clone()
    };

    let mut vec_header = BasicBlock::new(vec_header_id, param_types);
    vec_header.ops.push(EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc: keep_going,
        bb_true: vec_body_id,
        bb_false: exit_target,
        true_args: TermArgs::Classes(vec![]),
        false_args: TermArgs::Classes(exit_args),
    });
    let mut vec_body = BasicBlock::new(vec_body_id, vec![]);
    vec_body.ops.extend(body_ops);
    vec_body.ops.push(EffectfulOp::Jump {
        target: vec_header_id,
        args: TermArgs::Classes(back_args),
    });

    // The preheader entered the scalar loop; it now enters the vector one with
    // the same values, the accumulators and the induction vector's start.
    match func.blocks[edges.preheader_idx].ops.last_mut() {
        Some(EffectfulOp::Jump { target, args }) if *target == header_id => {
            *target = vec_header_id;
            let mut entry: Vec<ClassId> = args.class_ids().collect();
            entry.extend(preheader_extra);
            *args = TermArgs::Classes(entry);
        }
        _ => return Err("the preheader does not jump to the header".into()),
    }

    func.blocks.push(vec_header);
    func.blocks.push(vec_body);
    func.blocks.extend(new_blocks);
    Ok((vec_header_id, induction.is_some()))
}

/// `never` where `first - second` is in the check's range, and `bound` where it is
/// not. A value in place of a branch: the vector loop's own first test fails on
/// `never`, and control is already in the untouched scalar loop.
fn unless_overlapping(
    egraph: &mut EGraph,
    check: &OverlapCheck,
    first: ClassId,
    second: ClassId,
    never: ClassId,
    bound: ClassId,
) -> ClassId {
    let mut node = |op, children| {
        egraph.add(ENode {
            op: Op::Pure(op),
            children,
        })
    };
    let distance = node(PureOp::Sub, smallvec![first, second]);
    let below = node(PureOp::Iconst(-check.low, Type::I64), smallvec![]);
    let from_low = node(PureOp::Add, smallvec![distance, below]);
    let length = node(
        PureOp::Iconst(check.high - check.low + 1, Type::I64),
        smallvec![],
    );
    let inside = node(PureOp::Icmp(CondCode::Ult), smallvec![from_low, length]);
    node(
        PureOp::Select(CondCode::Ult),
        smallvec![inside, never, bound],
    )
}

/// Two constant vectors added lane by lane, wrapping in each lane.
fn lanes_add(lanes: Lanes, a: u128, b: u128) -> u128 {
    let bits = lanes.lane_bits();
    let mask = (1u128 << bits) - 1;
    (0..lanes.count()).fold(0, |acc, i| {
        let shift = i * bits;
        let lane = (((a >> shift) & mask) + ((b >> shift) & mask)) & mask;
        acc | (lane << shift)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_add_wraps_each_lane_alone() {
        // 0xFF + 1 in a byte lane is 0 and carries nothing into the next lane.
        assert_eq!(lanes_add(Lanes::I8x16, 0xFF, 1), 0);
        let start = lanes_add(
            Lanes::I32x4,
            Lanes::I32x4.splat_bits(5),
            Lanes::I32x4.iota_bits(),
        );
        assert_eq!(start, 0x0000_0008_0000_0007_0000_0006_0000_0005);
        // Two negative top lanes: the carry out of the vector is dropped too.
        let minus_one = Lanes::I64x2.splat_bits(-1);
        assert_eq!(
            lanes_add(Lanes::I64x2, minus_one, minus_one),
            Lanes::I64x2.splat_bits(-2)
        );
    }
}
