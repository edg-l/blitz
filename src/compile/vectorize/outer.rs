//! Outer-loop vectorization: a counted loop whose body holds one inner counted
//! loop, run a vector of outer iterations at a time.
//!
//! ```text
//! for j { sum = 0; for k { sum += a[i*n + k] * b[k*n + j]; } c[i*n + j] = sum; }
//! ```
//!
//! keeps four `j` in the lanes of every vector the nest computes: `sum`
//! becomes a vector the inner loop carries, `b[k*n + j]` a vector load and
//! `c[i*n + j] = sum` a vector store, while `a[i*n + k]`, the same for every
//! `j`, is one scalar load splatted. The inner counter stays scalar, so every
//! lane leaves the inner loop together.
//!
//! # Uniform and varying
//!
//! A value is *uniform* when every lane holds the same one: it does not read
//! the outer counter. Outer-loop invariants are, the inner counter is, and so
//! is a load from a uniform address ([`Lanewise`]). A uniform value is
//! computed once, as a scalar, and splatted where it meets a varying one. An
//! inner header parameter is uniform when what enters it and what the back
//! edge passes it are; the rest are carried as vectors, and need no
//! associativity, since each lane is its own `j`'s value.
//!
//! # What may move
//!
//! The inner loop's iterations for the four `j` of a vector run interleaved,
//! `k` by `k`, where the scalar nest ran each `j`'s to the end first. So the
//! inner loop may not store, and each of its loads has to be apart from every
//! store of the nest: proved so, or found so on entry by comparing the ranges the
//! two cover ([`RangeCheck`]). The accesses outside the inner loop run once per
//! `j` in body order, which [`overlap_checks`] judges as for a flat loop.
//! The original nest stays as the scalar tail, as in the flat case.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use crate::compile::alias::AliasInfo;
use crate::compile::dependence::{Access, OverlapCheck, disjoint, overlap_checks};
use crate::compile::indvar::{
    InductionVar, entry_values, header_arg, header_edges, induction_vars, single_node,
};
use crate::compile::licm::{LoopInfo, collect_loop_defined_classes};

use super::flatten::Joins;
use super::group::{Group, Member, group_moves, groups_of, store_effects};
use super::ranges::{MAX_RANGE_CHECKS, RangeCheck, Reach, Span, rises};
use super::repeat::WideTest;
use super::splice::{
    Entry, NOT_ENTERED, block_params, constant, enter_instead, entry_bound, induction_start,
    loaded_fields, place_uniform_loads,
};
use super::translate::Translator;
use super::ymm;
use super::{
    Counter, VecBound, accesses_of, chain, checks_on_entry, counter_of, effects_of, header_test,
    in_ymm_bound,
};

/// An outer counted loop and the one loop inside it, each a chain of blocks.
pub(super) struct Nest {
    /// The outer body before the inner loop.
    pub(super) pre: Vec<usize>,
    pub(super) inner: LoopInfo,
    /// The inner loop's body.
    pub(super) body: Vec<usize>,
    /// The outer body after the inner loop, back to the outer header.
    pub(super) post: Vec<usize>,
}

/// `outer` as a [`Nest`], or why it is not one.
pub(super) fn nest_of(
    func: &Function,
    outer: &LoopInfo,
    loops: &[LoopInfo],
) -> Result<Nest, String> {
    let inside: Vec<&LoopInfo> = loops
        .iter()
        .filter(|l| l.header_idx != outer.header_idx && outer.body.contains(&l.header_idx))
        .collect();
    let [inner] = inside[..] else {
        return Err(format!("{} loops inside, not one", inside.len()));
    };
    let outer_id = func.blocks[outer.header_idx].id;
    let inner_id = func.blocks[inner.header_idx].id;
    let around: BTreeSet<usize> = outer.body.difference(&inner.body).copied().collect();
    let (start, _) = header_test(func, outer)?;
    let pre = chain(func, start, inner_id, &around)?;
    let (body_start, exit) = header_test(func, inner)?;
    let body = chain(func, body_start, inner_id, &inner.body)?;
    let post = chain(func, exit, outer_id, &around)?;
    if 1 + pre.len() + post.len() + inner.body.len() != outer.body.len()
        || 1 + body.len() != inner.body.len()
    {
        return Err("the nest has blocks off its chains".into());
    }
    Ok(Nest {
        pre,
        inner: inner.clone(),
        body,
        post,
    })
}

/// Which values of a nest are uniform: the same in every lane.
struct Lanewise<'a> {
    egraph: &'a EGraph,
    counter: ClassId,
    loop_defined: &'a BTreeSet<ClassId>,
    /// Header parameters taken as uniform: those the outer loop carries
    /// unchanged, and the inner loop's still assumed to be.
    params: BTreeSet<ClassId>,
    /// Each load of the nest, by result: its address.
    loads: BTreeMap<ClassId, ClassId>,
    memo: HashMap<ClassId, bool>,
}

impl Lanewise<'_> {
    fn uniform(&mut self, c: ClassId) -> bool {
        let c = self.egraph.unionfind.find_immutable(c);
        if let Some(&known) = self.memo.get(&c) {
            return known;
        }
        // A class can reach itself through a parameter; the pessimistic entry
        // is what stops the walk.
        self.memo.insert(c, false);
        let uniform = if c == self.counter {
            false
        } else if self.params.contains(&c) {
            true
        } else if let Some(&addr) = self.loads.get(&c) {
            self.uniform(addr)
        } else if self.loop_defined.contains(&c) {
            false
        } else {
            match single_node(self.egraph, c) {
                Some(node) => {
                    let children = node.children.clone();
                    children
                        .iter()
                        .all(|&k| k == ClassId::NONE || self.uniform(k))
                }
                None => false,
            }
        };
        self.memo.insert(c, uniform);
        uniform
    }
}

/// One inner header parameter: where it enters and what the back edge passes.
struct InnerParam {
    class: ClassId,
    ty: Type,
    entry: ClassId,
    back: ClassId,
    uniform: bool,
}

/// Vectorize `outer`, a loop with one loop inside it. Returns the vector
/// loops' headers and a description, or why the nest was refused.
pub(super) fn vectorize_outer(
    func: &mut Function,
    egraph: &mut EGraph,
    outer: &LoopInfo,
    loops: &[LoopInfo],
    alias: &AliasInfo,
) -> Result<(Vec<BlockId>, String), String> {
    if outer.header_idx == 0 {
        return Err("the loop is the entry block".into());
    }
    nest_of(func, outer, loops)?;
    let edges = header_edges(func, egraph, outer).ok_or("no single preheader")?;
    // A preheader is a new block, which moves no index but may join the body
    // of nothing; the nest is read again after it.
    let nest = nest_of(func, outer, loops)?;
    let counter = counter_of(func, egraph, outer, edges.preheader_idx)
        .ok_or("no counter stepped by one to a limit the loop does not change")?;
    if counter.step != 1 {
        return Err("an outer counter that does not step up by one".into());
    }

    // The effects, the three chains' end to end, and where each chain starts.
    let segments = [
        effects_of(func, &nest.pre),
        effects_of(func, &nest.body),
        effects_of(func, &nest.post),
    ];
    let body_range = segments[0].len()..segments[0].len() + segments[1].len();
    let effects: Vec<EffectfulOp> = segments.concat();
    let lanes = lanes_of(&effects, &body_range)?;
    let per_vector = i64::from(lanes.count());

    let loop_defined = collect_loop_defined_classes(func, egraph, &outer.body);
    let mut lanewise = Lanewise {
        egraph,
        counter: counter.class,
        loop_defined: &loop_defined,
        params: BTreeSet::new(),
        loads: effects
            .iter()
            .filter_map(|op| match op {
                EffectfulOp::Load { addr, result, .. } => Some((
                    egraph.unionfind.find_immutable(result.class()),
                    addr.class(),
                )),
                _ => None,
            })
            .collect(),
        memo: HashMap::new(),
    };
    let inner_params = settle_params(func, &mut lanewise, outer, &nest.inner, counter.param_idx)?;
    let Some(EffectfulOp::Branch { cond, cc, .. }) =
        func.blocks[nest.inner.header_idx].ops.last().cloned()
    else {
        unreachable!("header_test admitted the inner header");
    };
    if !lanewise.uniform(cond.class()) {
        return Err("an inner loop whose lanes would leave it at different times".into());
    }

    // Addresses over the outer counter and uniform values.
    let accesses = accesses_of(egraph, &effects, &counter, &mut |leaf| {
        leaf == counter.class || lanewise.uniform(leaf)
    });
    let uniform_loads: BTreeSet<usize> = effects
        .iter()
        .enumerate()
        .filter(|(_, op)| match op {
            EffectfulOp::Load { result, .. } => lanewise.uniform(result.class()),
            _ => false,
        })
        .map(|(position, _)| position)
        .collect();
    let uniform = uniform_classes(&mut lanewise, &effects, &inner_params, cond.class());

    let iv = InductionVar {
        class: counter.class,
        param_idx: counter.param_idx,
        step: counter.step,
    };
    let scalar = |p| uniform_loads.contains(&p);
    let groups = groups_of(&effects, &accesses, &iv, lanes, &scalar, false)?;
    if let Some(why) = groups.iter().find_map(|g| group_moves(g, &effects)) {
        return Err(why.into());
    }
    let one_part = |g: &Group| {
        let part = |m: &Member| segment_of(&body_range, m.position);
        g.members.iter().all(|m| part(m) == part(&g.members[0]))
    };
    if !groups.iter().all(one_part) {
        return Err("one record's accesses in two parts of the nest".into());
    }
    let over_reads = groups.iter().any(Group::over_reads);
    // A nest's body is long, whatever it holds: the inner loop is in it.
    let in_ymm = in_ymm_bound(func, egraph, &counter, (per_vector, over_reads), usize::MAX);
    let (in_twos, checks) = checks_on_entry(in_ymm.is_some(), |vectors| {
        let window = vectors * per_vector;
        around_checks(egraph, alias, &accesses, &body_range, &iv, window)
    })?;
    let in_ymm = in_ymm.filter(|_| in_twos);
    let inner_counter = counter_of(func, egraph, &nest.inner, nest.inner.entries[0]);
    let spans = Span::of(&counter).zip(inner_counter.as_ref().and_then(Span::of));
    let ranges = range_checks(egraph, alias, &accesses, &body_range, &iv, spans)?;

    let vec_bound = counter.vector_bound(per_vector, over_reads)?;
    let param_steps: BTreeMap<ClassId, i64> = induction_vars(func, egraph, outer)
        .into_iter()
        .map(|iv| (iv.class, iv.step))
        .collect();

    let outer_id = func.blocks[outer.header_idx].id;
    let shape = Shape {
        outer_id,
        test_lines: [outer, &nest.inner].map(|l| func.blocks[l.header_idx].end_line()),
        preheader_idx: edges.preheader_idx,
        outer_types: func.blocks[outer.header_idx].param_types.clone(),
        inner_params,
        cond: cond.class(),
        cc,
        effects,
        body_range,
        uniform_loads: uniform_loads.into_iter().collect(),
        uniform,
        loop_defined,
        param_steps,
        lanes,
        per_vector,
        vec_bound,
        checks,
        ranges,
    };
    let entry_params = entry_values(func, egraph, outer, &edges).ok_or(NOT_ENTERED)?;
    // Before the splice: nothing may be refused once the function has changed.
    let ymm_bound = in_ymm
        .map(|(_, bound)| shape.bound_on_entry(egraph, &counter, &bound, &entry_params))
        .transpose()?;
    let blocks = splice_outer(func, egraph, &shape, &groups, &counter, &entry_params)?;
    let mut vec_headers = vec![blocks[0], blocks[2]];
    if let Some(bound) = ymm_bound {
        let test = WideTest {
            counter: counter.param_idx,
            cc: counter.vector_test(),
            bound,
        };
        let how = (lanes, &test);
        let wide = ymm::nest_in_front(func, egraph, shape.preheader_idx, blocks, &groups, how);
        vec_headers.extend(wide.into_iter().flatten());
    }
    count_shape(&shape, &counter, vec_headers.len() > 2);
    let elements = match counter.range() {
        Some((lo, hi)) => format!("elements {lo}..{hi}"),
        None => "a runtime trip count".into(),
    };
    Ok((
        vec_headers,
        format!(
            "b{outer_id}: outer loop around b{} in {lanes:?} lanes, {} uniform load(s), \
             {elements}, {} range check(s)",
            func.blocks[nest.inner.header_idx].id,
            shape.uniform_loads.len(),
            shape.ranges.len()
        ),
    ))
}

/// Counts what the nest was a case of, for the fuzz harness's table.
fn count_shape(shape: &Shape, counter: &Counter, in_ymm: bool) {
    for (name, is) in [
        ("vec-outer-runtime", counter.range().is_none()),
        ("vec-outer-ranges", !shape.ranges.is_empty()),
        ("vec-outer-ymm", in_ymm),
    ] {
        if is {
            crate::trace::fired(name);
        }
    }
}

/// Which chain of the nest the effect at `position` is in: 0 before the inner
/// loop, 1 inside it, 2 after it.
fn segment_of(body_range: &Range<usize>, position: usize) -> usize {
    usize::from(position >= body_range.start) + usize::from(position >= body_range.end)
}

/// Returns the lane width the nest's stores fix, or why its effects are not ones
/// a vector nest can make.
fn lanes_of(effects: &[EffectfulOp], body_range: &Range<usize>) -> Result<Lanes, String> {
    let mut counts = BTreeSet::new();
    for (position, op) in effects.iter().enumerate() {
        match op {
            EffectfulOp::Store { .. } if body_range.contains(&position) => {
                return Err("a store inside the inner loop".into());
            }
            EffectfulOp::Store { ty, .. } => {
                let lanes = Lanes::holding(ty).ok_or_else(|| format!("a {ty:?} store"))?;
                counts.insert(lanes.count());
            }
            EffectfulOp::Load { .. } => {}
            other => return Err(format!("the nest has a {other:?}")),
        }
    }
    let [count] = counts.into_iter().collect::<Vec<_>>()[..] else {
        return Err("a nest that stores nothing, or stores of different widths".into());
    };
    Ok(Lanes::ALL
        .into_iter()
        .find(|l| l.count() == count)
        .expect("a count some lane width has"))
}

/// Finds which header parameters of the two loops are uniform, and records them
/// in `lanewise`. Returns the inner loop's.
///
/// The outer loop's parameters other than the counter must be carried
/// unchanged. The inner loop's are uniform until what enters them or comes back
/// round is not.
fn settle_params(
    func: &Function,
    lanewise: &mut Lanewise,
    outer: &LoopInfo,
    inner: &LoopInfo,
    counter_idx: usize,
) -> Result<Vec<InnerParam>, String> {
    let (&[outer_latch], &[inner_latch], &[inner_entry]) =
        (&outer.latches[..], &inner.latches[..], &inner.entries[..])
    else {
        return Err("a loop with more than one back edge or entry".into());
    };
    let egraph = lanewise.egraph;
    let class_of = |block, idx| {
        egraph
            .block_param_class(block, idx as u32)
            .ok_or("a header parameter with no class")
    };
    let outer_header = &func.blocks[outer.header_idx];
    for idx in (0..outer_header.param_types.len()).filter(|&idx| idx != counter_idx) {
        let param = class_of(outer_header.id, idx)?;
        let back =
            header_arg(func, outer_latch, outer_header.id, idx).ok_or("no back-edge value")?;
        if egraph.unionfind.find_immutable(back) != param {
            return Err("an outer-loop value that changes each iteration".into());
        }
        lanewise.params.insert(param);
    }
    let inner_header = &func.blocks[inner.header_idx];
    let mut params = Vec::new();
    for (idx, ty) in inner_header.param_types.iter().enumerate() {
        let class = class_of(inner_header.id, idx)?;
        lanewise.params.insert(class);
        params.push(InnerParam {
            class,
            ty: ty.clone(),
            entry: header_arg(func, inner_entry, inner_header.id, idx).ok_or("no entry value")?,
            back: header_arg(func, inner_latch, inner_header.id, idx)
                .ok_or("no back-edge value")?,
            uniform: true,
        });
    }
    loop {
        lanewise.memo.clear();
        let mut changed = false;
        for p in params.iter_mut().filter(|p| p.uniform) {
            if !lanewise.uniform(p.entry) || !lanewise.uniform(p.back) {
                p.uniform = false;
                lanewise.params.remove(&p.class);
                changed = true;
            }
        }
        if !changed {
            lanewise.memo.clear();
            return Ok(params);
        }
    }
}

/// Returns the uniform ones among every class the nest names.
fn uniform_classes(
    lanewise: &mut Lanewise,
    effects: &[EffectfulOp],
    inner_params: &[InnerParam],
    cond: ClassId,
) -> BTreeSet<ClassId> {
    let egraph = lanewise.egraph;
    let mut roots = vec![cond];
    roots.extend(inner_params.iter().flat_map(|p| [p.class, p.entry, p.back]));
    for op in effects {
        op.for_each_class_id(|c| roots.push(c));
    }
    let mut seen = BTreeSet::new();
    while let Some(c) = roots.pop() {
        let c = egraph.unionfind.find_immutable(c);
        if c == ClassId::NONE || !seen.insert(c) {
            continue;
        }
        lanewise.uniform(c);
        if let Some(node) = single_node(egraph, c) {
            roots.extend(node.children.iter().copied());
        }
    }
    let settled = lanewise.memo.iter();
    settled.filter(|&(_, &u)| u).map(|(&c, _)| c).collect()
}

/// Returns what to ask on entry about the accesses outside the inner loop, or why no
/// answer lets them run a vector of outer iterations at a time.
fn around_checks(
    egraph: &EGraph,
    alias: &AliasInfo,
    accesses: &[Access],
    body_range: &Range<usize>,
    iv: &InductionVar,
    per_vector: i64,
) -> Result<Vec<OverlapCheck>, String> {
    let around: Vec<Access> = accesses
        .iter()
        .enumerate()
        .filter(|(p, _)| !body_range.contains(p))
        .map(|(_, a)| a.clone())
        .collect();
    overlap_checks(&around, iv, per_vector, alias, egraph, &mut |_, _| false)
        .map_err(|conflict| format!("outside the inner loop, {conflict}"))
}

/// Returns what to ask on entry about each load of the inner loop and each store of
/// the nest that are not proved apart, or why asking would not settle it. `spans` are
/// the outer and the inner counter's.
fn range_checks(
    egraph: &EGraph,
    alias: &AliasInfo,
    accesses: &[Access],
    body_range: &Range<usize>,
    iv: &InductionVar,
    spans: Option<(Span, Span)>,
) -> Result<Vec<RangeCheck>, String> {
    let mut checks = Vec::new();
    for load in &accesses[body_range.clone()] {
        for store in accesses.iter().filter(|s| s.is_store) {
            if disjoint(load, store, iv, alias, egraph) {
                continue;
            }
            let (outer, inner) = spans
                .clone()
                .ok_or("a load that may read what the nest stores, over an unknown range")?;
            if !rises(load, iv) || !rises(store, iv) || !inner.moves_linearly(egraph, load.addr) {
                return Err("a load in the inner loop that may read what the nest stores".into());
            }
            checks.push(RangeCheck {
                first: Reach::of(load),
                second: Reach::of(store),
                counter: outer,
                inner: Some(inner),
            });
        }
    }
    if checks.len() > MAX_RANGE_CHECKS {
        return Err("too many pairs of accesses to compare on entry".into());
    }
    Ok(checks)
}

/// What the analysis of a nest settled, for [`splice_outer`].
struct Shape {
    outer_id: BlockId,
    /// The source lines of the outer and the inner header's tests.
    test_lines: [Line; 2],
    preheader_idx: usize,
    outer_types: Vec<Type>,
    inner_params: Vec<InnerParam>,
    /// The inner header's test, uniform.
    cond: ClassId,
    cc: CondCode,
    effects: Vec<EffectfulOp>,
    body_range: Range<usize>,
    /// Positions of the loads every lane makes from one address.
    uniform_loads: Vec<usize>,
    uniform: BTreeSet<ClassId>,
    loop_defined: BTreeSet<ClassId>,
    param_steps: BTreeMap<ClassId, i64>,
    lanes: Lanes,
    per_vector: i64,
    vec_bound: VecBound,
    /// What must not hold on entry for the vector nest to run at all.
    checks: Vec<OverlapCheck>,
    ranges: Vec<RangeCheck>,
}

impl Shape {
    /// The limit a vector nest tests the outer counter against, computed on entry.
    fn bound_on_entry(
        &self,
        egraph: &mut EGraph,
        counter: &Counter,
        bound: &VecBound,
        params: &BTreeMap<ClassId, ClassId>,
    ) -> Result<ClassId, String> {
        let entry = Entry {
            params,
            loop_defined: &self.loop_defined,
        };
        entry_bound(egraph, counter, bound, &entry, &self.checks, &self.ranges)
    }
}

/// Put a vector nest between the outer preheader and the outer header:
/// `vec_outer` tests the counter, `vec_pre` runs the chain before the inner
/// loop, `vec_inner`/`vec_body` the inner loop with its varying parameters as
/// vectors, `vec_post` the chain after it, back to `vec_outer`. Returns the five in that
/// order.
fn splice_outer(
    func: &mut Function,
    egraph: &mut EGraph,
    shape: &Shape,
    groups: &[Group],
    counter: &Counter,
    entry_params: &BTreeMap<ClassId, ClassId>,
) -> Result<[BlockId; 5], String> {
    let lanes = shape.lanes;
    let ids: [BlockId; 5] = std::array::from_fn(|_| func.fresh_block_id());
    let [vec_outer, vec_pre, vec_inner, vec_body, vec_post] = ids;

    let arity = shape.outer_types.len();
    let mut outer_params = block_params(egraph, vec_outer, &shape.outer_types);
    let inner_types: Vec<Type> = shape
        .inner_params
        .iter()
        .map(|p| if p.uniform { p.ty.clone() } else { Type::V128 })
        .collect();
    let inner_vec_params = block_params(egraph, vec_inner, &inner_types);

    let mut substitution = BTreeMap::new();
    for (idx, &vec) in outer_params.iter().enumerate() {
        if let Some(scalar) = egraph.block_param_class(shape.outer_id, idx as u32) {
            substitution.insert(scalar, vec);
        }
    }
    let mut memo = HashMap::new();
    for (p, &vec) in shape.inner_params.iter().zip(&inner_vec_params) {
        if p.uniform {
            substitution.insert(p.class, vec);
        } else {
            memo.insert(p.class, Some(vec));
        }
    }
    let mut tr = Translator {
        lanes,
        counter: counter.class,
        induction_param: (vec_outer, arity as u32),
        induction: None,
        substitution,
        uniform: shape.uniform.clone(),
        joins: &Joins::default(),
        groups,
        loads: loaded_fields(egraph, groups),
        group_fields: HashMap::new(),
        param_steps: &shape.param_steps,
        loop_defined: &shape.loop_defined,
        invariant_cache: HashMap::new(),
        rebuild_memo: HashMap::new(),
        memo,
        wide_memo: HashMap::new(),
        pairs: HashMap::new(),
        widened: false,
        converted: false,
        effects: Vec::new(),
    };

    let uniform = shape.uniform_loads.iter();
    let uniform = uniform.map(|&at| (at, &shape.effects[at]));
    let mut placed = place_uniform_loads(&mut tr, egraph, uniform)?;
    // Each inner parameter's way in and way round: a scalar when uniform, a
    // vector otherwise.
    let mut entry_args = Vec::new();
    let mut back_args = Vec::new();
    for p in &shape.inner_params {
        let mut lane_value = |c| {
            if p.uniform {
                tr.scalar(egraph, c)
            } else {
                tr.of(egraph, c)
            }
        };
        entry_args
            .push(lane_value(p.entry).ok_or("an inner loop's entry value that is not lane-wise")?);
        back_args.push(
            lane_value(p.back).ok_or("an inner loop's back-edge value that is not lane-wise")?,
        );
    }
    let cond = tr
        .scalar(egraph, shape.cond)
        .ok_or("an inner test not in the vector nest's terms")?;
    placed.extend(store_effects(&mut tr, egraph, groups)?);
    let induction = tr.induction;
    placed.extend(tr.effects);
    placed.sort_by_key(|&(key, _)| key);
    let mut parts: [Vec<EffectfulOp>; 3] = Default::default();
    for ((position, _), op) in placed {
        parts[segment_of(&shape.body_range, position)].push(op);
    }
    let [pre_ops, body_ops, post_ops] = parts;

    // The outer counter steps a vector at a time, the induction vector with it.
    let vec_j = outer_params[counter.param_idx];
    let bound = shape.bound_on_entry(egraph, counter, &shape.vec_bound, entry_params)?;
    let order = counter.vector_test();
    let keep_going = egraph.add_op(PureOp::Icmp(order), &[vec_j, bound]);
    let step = constant(egraph, shape.per_vector, &counter.ty);
    let mut next = outer_params.clone();
    next[counter.param_idx] = egraph.add_op(PureOp::Add, &[vec_j, step]);
    let mut entry_extra = Vec::new();
    let mut outer_types = shape.outer_types.clone();
    if let Some(induction) = induction {
        outer_types.push(Type::V128);
        entry_extra.push(induction_start(egraph, counter, lanes, shape.per_vector));
        let by = VecOp::Const(lanes.splat_bits(shape.per_vector));
        let by = Translator::vec(egraph, by, &[]);
        next.push(Translator::vec(egraph, VecOp::Add(lanes), &[induction, by]));
    }
    outer_params.truncate(arity);

    // The preheader entered the scalar nest; it now enters the vector one.
    enter_instead(
        func,
        shape.preheader_idx,
        shape.outer_id,
        vec_outer,
        entry_extra,
    )?;
    let mut block = |id: BlockId, types: Vec<Type>, mut ops: Vec<EffectfulOp>, end: EffectfulOp| {
        let mut b = BasicBlock::new(id, types);
        ops.push(end);
        b.ops = ops;
        func.blocks.push(b);
    };
    let jump = |target, args| EffectfulOp::Jump {
        target,
        args: TermArgs::Classes(args),
    };
    let branch = |cond, cc, bb_true, bb_false, false_args, line| EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc,
        bb_true,
        bb_false,
        true_args: TermArgs::Classes(vec![]),
        false_args: TermArgs::Classes(false_args),
        line,
    };
    let [outer_line, inner_line] = shape.test_lines;
    let outer_test = branch(
        keep_going,
        order,
        vec_pre,
        shape.outer_id,
        outer_params,
        outer_line,
    );
    block(vec_outer, outer_types, vec![], outer_test);
    block(vec_pre, vec![], pre_ops, jump(vec_inner, entry_args));
    let inner_test = branch(cond, shape.cc, vec_body, vec_post, vec![], inner_line);
    block(vec_inner, inner_types, vec![], inner_test);
    block(vec_body, vec![], body_ops, jump(vec_inner, back_args));
    block(vec_post, vec![], post_ops, jump(vec_outer, next));
    Ok(ids)
}
