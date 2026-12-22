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
//! inner loop may not store, and each of its loads has to be proved apart from
//! every store of the nest. The accesses outside the inner loop run once per
//! `j` in body order, which [`window_conflict`] judges as for a flat loop.
//! The original nest stays as the scalar tail, as in the flat case.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use crate::compile::alias::AliasInfo;
use crate::compile::dependence::{Access, disjoint, window_conflict};
use crate::compile::indvar::{
    InductionVar, Linear, header_arg, header_edges, induction_vars, linear_form, single_node,
};
use crate::compile::licm::{LoopInfo, collect_loop_defined_classes};

use super::group::{Group, group_moves, groups_of, store_effects};
use super::translate::Translator;
use super::{chain, counter_of, effects_of, header_test, lanes_add};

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
    let (lo, hi) = counter
        .range()
        .ok_or("an outer counter whose ends are not constants")?;
    if counter.step != 1 {
        return Err("an outer counter that does not step up by one".into());
    }
    let outer_id = func.blocks[outer.header_idx].id;
    let inner_id = func.blocks[nest.inner.header_idx].id;
    let (&[outer_latch], &[inner_latch], &[inner_entry]) = (
        &outer.latches[..],
        &nest.inner.latches[..],
        &nest.inner.entries[..],
    ) else {
        return Err("a loop with more than one back edge or entry".into());
    };

    // The effects, the three chains' end to end, and where each chain starts.
    let segments = [
        effects_of(func, &nest.pre),
        effects_of(func, &nest.body),
        effects_of(func, &nest.post),
    ];
    let body_range = segments[0].len()..segments[0].len() + segments[1].len();
    let effects: Vec<EffectfulOp> = segments.concat();
    for (position, op) in effects.iter().enumerate() {
        match op {
            EffectfulOp::Store { .. } if body_range.contains(&position) => {
                return Err("a store inside the inner loop".into());
            }
            EffectfulOp::Store { ty, .. } if Lanes::of(ty).is_none() => {
                return Err(format!("a {ty:?} store"));
            }
            EffectfulOp::Store { .. } | EffectfulOp::Load { .. } => {}
            other => return Err(format!("the nest has a {other:?}")),
        }
    }

    // Which values are uniform. The outer loop's other parameters must be
    // carried unchanged; the inner loop's are uniform until what enters them
    // or comes back round is not.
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
    let outer_types = func.blocks[outer.header_idx].param_types.clone();
    for idx in (0..outer_types.len()).filter(|&idx| idx != counter.param_idx) {
        let param = egraph
            .block_param_class(outer_id, idx as u32)
            .ok_or("a header parameter with no class")?;
        let back = header_arg(func, outer_latch, outer_id, idx).ok_or("no back-edge value")?;
        if egraph.unionfind.find_immutable(back) != param {
            return Err("an outer-loop value that changes each iteration".into());
        }
        lanewise.params.insert(param);
    }
    let mut inner_params = Vec::new();
    for (idx, ty) in func.blocks[nest.inner.header_idx]
        .param_types
        .iter()
        .enumerate()
    {
        let class = egraph
            .block_param_class(inner_id, idx as u32)
            .ok_or("a header parameter with no class")?;
        let entry = header_arg(func, inner_entry, inner_id, idx).ok_or("no entry value")?;
        let back = header_arg(func, inner_latch, inner_id, idx).ok_or("no back-edge value")?;
        lanewise.params.insert(class);
        inner_params.push(InnerParam {
            class,
            ty: ty.clone(),
            entry,
            back,
            uniform: true,
        });
    }
    loop {
        lanewise.memo.clear();
        let mut changed = false;
        for p in inner_params.iter_mut().filter(|p| p.uniform) {
            if !lanewise.uniform(p.entry) || !lanewise.uniform(p.back) {
                p.uniform = false;
                lanewise.params.remove(&p.class);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    lanewise.memo.clear();
    let Some(EffectfulOp::Branch { cond, cc, .. }) =
        func.blocks[nest.inner.header_idx].ops.last().cloned()
    else {
        unreachable!("header_test admitted the inner header");
    };
    if !lanewise.uniform(cond.class()) {
        return Err("an inner loop whose lanes would leave it at different times".into());
    }

    // The lane width the stores fix.
    let store_lanes: BTreeSet<u32> = effects
        .iter()
        .filter_map(|op| match op {
            EffectfulOp::Store { ty, .. } => Lanes::of(ty).map(|l| l.count()),
            _ => None,
        })
        .collect();
    let [per_vector] = store_lanes.into_iter().collect::<Vec<_>>()[..] else {
        return Err("a nest that stores nothing, or stores of different widths".into());
    };
    let lanes = Lanes::ALL
        .into_iter()
        .find(|l| l.count() == per_vector)
        .expect("a count some lane width has");
    let per_vector = i64::from(per_vector);

    // Addresses over the outer counter and uniform values.
    let iv = InductionVar {
        class: counter.class,
        param_idx: counter.param_idx,
        step: counter.step,
    };
    let accesses: Vec<Access> = effects
        .iter()
        .map(|op| {
            let (addr, ty, is_store) = match op {
                EffectfulOp::Load { addr, ty, .. } => (addr.class(), ty, false),
                EffectfulOp::Store { addr, ty, .. } => (addr.class(), ty, true),
                _ => unreachable!("only loads and stores are left"),
            };
            Access {
                addr,
                form: linear_form(egraph, addr, &mut |leaf| {
                    if leaf == counter.class || lanewise.uniform(leaf) {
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
    let uniform_loads: BTreeSet<usize> = effects
        .iter()
        .enumerate()
        .filter(|(_, op)| match op {
            EffectfulOp::Load { result, .. } => lanewise.uniform(result.class()),
            _ => false,
        })
        .map(|(position, _)| position)
        .collect();
    // Every class the nest names, settled, for the translation to ask.
    let mut roots: Vec<ClassId> = effects
        .iter()
        .flat_map(|op| match op {
            EffectfulOp::Load { addr, result, .. } => vec![addr.class(), result.class()],
            EffectfulOp::Store { addr, val, .. } => vec![addr.class(), val.class()],
            _ => vec![],
        })
        .collect();
    roots.extend(inner_params.iter().flat_map(|p| [p.class, p.entry, p.back]));
    roots.push(cond.class());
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
    let uniform: BTreeSet<ClassId> = lanewise
        .memo
        .iter()
        .filter(|&(_, &u)| u)
        .map(|(&c, _)| c)
        .collect();
    let groups = groups_of(&effects, &accesses, &iv, lanes, &|p| {
        uniform_loads.contains(&p)
    })?;
    if let Some(why) = groups.iter().find_map(|g| group_moves(g, &effects)) {
        return Err(why.into());
    }
    let segment_of = |position: usize| {
        usize::from(position >= body_range.start) + usize::from(position >= body_range.end)
    };
    for g in &groups {
        let first = segment_of(g.members[0].position);
        if g.members.iter().any(|m| segment_of(m.position) != first) {
            return Err("one record's accesses in two parts of the nest".into());
        }
    }
    let around: Vec<Access> = accesses
        .iter()
        .enumerate()
        .filter(|(p, _)| !body_range.contains(p))
        .map(|(_, a)| a.clone())
        .collect();
    if let Some(conflict) = window_conflict(&around, &iv, per_vector, alias, egraph) {
        return Err(format!("outside the inner loop, {conflict}"));
    }
    for load in &accesses[body_range.clone()] {
        if accesses
            .iter()
            .any(|s| s.is_store && !disjoint(load, s, &iv, alias, egraph))
        {
            return Err("a load in the inner loop that may read what the nest stores".into());
        }
    }

    // At least one whole vector of outer iterations.
    let vectorizable = hi - lo - i64::from(groups.iter().any(Group::over_reads));
    if vectorizable < per_vector {
        return Err("fewer iterations than one vector holds".into());
    }
    let whole = (vectorizable / per_vector) * per_vector;
    let param_steps: BTreeMap<ClassId, i64> = induction_vars(func, egraph, outer)
        .into_iter()
        .map(|iv| (iv.class, iv.step))
        .collect();

    let shape = Shape {
        outer_id,
        preheader_idx: edges.preheader_idx,
        counter_idx: counter.param_idx,
        init: lo,
        outer_types,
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
        vec_bound: lo + whole,
    };
    let vec_headers = splice_outer(func, egraph, &shape, &groups, counter.class)?;
    Ok((
        vec_headers,
        format!(
            "b{outer_id}: outer loop around b{inner_id} in {lanes:?} lanes, {} uniform load(s), \
             elements {lo}..{hi}, {whole} iterations vectorized",
            shape.uniform_loads.len()
        ),
    ))
}

/// What the analysis of a nest settled, for [`splice_outer`].
struct Shape {
    outer_id: BlockId,
    preheader_idx: usize,
    counter_idx: usize,
    init: i64,
    outer_types: Vec<Type>,
    inner_params: Vec<InnerParam>,
    /// The inner header's test, uniform.
    cond: ClassId,
    cc: CondCode,
    effects: Vec<EffectfulOp>,
    body_range: std::ops::Range<usize>,
    /// Positions of the loads every lane makes from one address.
    uniform_loads: Vec<usize>,
    uniform: BTreeSet<ClassId>,
    loop_defined: BTreeSet<ClassId>,
    param_steps: BTreeMap<ClassId, i64>,
    lanes: Lanes,
    per_vector: i64,
    vec_bound: i64,
}

/// Put a vector nest between the outer preheader and the outer header:
/// `vec_outer` tests the counter, `vec_pre` runs the chain before the inner
/// loop, `vec_inner`/`vec_body` the inner loop with its varying parameters as
/// vectors, `vec_post` the chain after it, back to `vec_outer`.
fn splice_outer(
    func: &mut Function,
    egraph: &mut EGraph,
    shape: &Shape,
    groups: &[Group],
    counter: ClassId,
) -> Result<Vec<BlockId>, String> {
    let lanes = shape.lanes;
    let ids: [BlockId; 5] = std::array::from_fn(|_| func.fresh_block_id());
    let [vec_outer, vec_pre, vec_inner, vec_body, vec_post] = ids;
    let param = |egraph: &mut EGraph, block: BlockId, idx: usize, ty: &Type| {
        egraph.add(ENode {
            op: Op::Pure(PureOp::BlockParam(block, idx as u32, ty.clone())),
            children: smallvec![],
        })
    };
    let constant = |egraph: &mut EGraph, v: i64, ty: &Type| {
        egraph.add(ENode {
            op: Op::Pure(PureOp::Iconst(v, ty.clone())),
            children: smallvec![],
        })
    };

    let arity = shape.outer_types.len();
    let mut outer_params: Vec<ClassId> = shape
        .outer_types
        .iter()
        .enumerate()
        .map(|(idx, ty)| param(egraph, vec_outer, idx, ty))
        .collect();
    let inner_types: Vec<Type> = shape
        .inner_params
        .iter()
        .map(|p| if p.uniform { p.ty.clone() } else { Type::V128 })
        .collect();
    let inner_vec_params: Vec<ClassId> = inner_types
        .iter()
        .enumerate()
        .map(|(idx, ty)| param(egraph, vec_inner, idx, ty))
        .collect();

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
    let mut loads = BTreeMap::new();
    for (k, g) in groups.iter().enumerate().filter(|(_, g)| !g.is_store) {
        for m in &g.members {
            loads.insert(egraph.unionfind.find_immutable(m.value), (k, m.field));
        }
    }
    let mut tr = Translator {
        lanes,
        counter,
        induction_param: (vec_outer, arity as u32),
        induction: None,
        substitution,
        uniform: shape.uniform.clone(),
        groups,
        loads,
        group_fields: HashMap::new(),
        param_steps: &shape.param_steps,
        loop_defined: &shape.loop_defined,
        invariant_cache: HashMap::new(),
        rebuild_memo: HashMap::new(),
        memo,
        effects: Vec::new(),
    };

    // The uniform loads first, in body order, each a scalar load in its own
    // place: a later one's address may read an earlier one.
    let mut placed = Vec::new();
    for &position in &shape.uniform_loads {
        let EffectfulOp::Load { addr, ty, result } = &shape.effects[position] else {
            unreachable!("a uniform load is a load");
        };
        let addr = tr
            .scalar(egraph, addr.class())
            .ok_or("a uniform address not in the vector nest's terms")?;
        let uid = egraph.fresh_effect_uid();
        let new = egraph.add(ENode {
            op: Op::Pseudo(PseudoOp::LoadResult(uid, ty.clone())),
            children: smallvec![],
        });
        tr.substitution
            .insert(egraph.unionfind.find_immutable(result.class()), new);
        placed.push((
            (position, 0),
            EffectfulOp::Load {
                addr: EffOperand::Class(addr),
                ty: ty.clone(),
                result: EffOperand::Class(new),
            },
        ));
    }
    // Each inner parameter's way in and way round: a scalar when uniform, a
    // vector otherwise.
    let lane_value = |tr: &mut Translator, egraph: &mut EGraph, c: ClassId, uniform: bool| {
        if uniform {
            tr.scalar(egraph, c)
        } else {
            tr.of(egraph, c)
        }
    };
    let mut entry_args = Vec::new();
    let mut back_args = Vec::new();
    for p in &shape.inner_params {
        entry_args.push(
            lane_value(&mut tr, egraph, p.entry, p.uniform)
                .ok_or("an inner loop's entry value that is not lane-wise")?,
        );
        back_args.push(
            lane_value(&mut tr, egraph, p.back, p.uniform)
                .ok_or("an inner loop's back-edge value that is not lane-wise")?,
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
        let part = usize::from(position >= shape.body_range.start)
            + usize::from(position >= shape.body_range.end);
        parts[part].push(op);
    }
    let [pre_ops, body_ops, post_ops] = parts;

    // The outer counter steps a vector at a time, the induction vector with it.
    let counter_ty = shape.outer_types[shape.counter_idx].clone();
    let vec_j = outer_params[shape.counter_idx];
    let bound = constant(egraph, shape.vec_bound, &counter_ty);
    let keep_going = egraph.add(ENode {
        op: Op::Pure(PureOp::Icmp(CondCode::Slt)),
        children: smallvec![vec_j, bound],
    });
    let step = constant(egraph, shape.per_vector, &counter_ty);
    let mut next = outer_params.clone();
    next[shape.counter_idx] = egraph.add(ENode {
        op: Op::Pure(PureOp::Add),
        children: smallvec![vec_j, step],
    });
    let mut entry_extra = Vec::new();
    let mut outer_types = shape.outer_types.clone();
    if let Some(induction) = induction {
        outer_types.push(Type::V128);
        let start = lanes_add(lanes, lanes.splat_bits(shape.init), lanes.iota_bits());
        entry_extra.push(Translator::vec(egraph, VecOp::Const(start), &[]));
        let by = Translator::vec(
            egraph,
            VecOp::Const(lanes.splat_bits(shape.per_vector)),
            &[],
        );
        next.push(Translator::vec(egraph, VecOp::Add(lanes), &[induction, by]));
        outer_params.push(induction);
    }

    let mut blocks = Vec::new();
    let mut block = |id: BlockId, types: Vec<Type>, mut ops: Vec<EffectfulOp>, end: EffectfulOp| {
        let mut b = BasicBlock::new(id, types);
        ops.push(end);
        b.ops = ops;
        blocks.push(b);
    };
    block(
        vec_outer,
        outer_types,
        vec![],
        EffectfulOp::Branch {
            cond: EffOperand::Class(keep_going),
            cc: CondCode::Slt,
            bb_true: vec_pre,
            bb_false: shape.outer_id,
            true_args: TermArgs::Classes(vec![]),
            false_args: TermArgs::Classes(outer_params[..arity].to_vec()),
        },
    );
    block(
        vec_pre,
        vec![],
        pre_ops,
        EffectfulOp::Jump {
            target: vec_inner,
            args: TermArgs::Classes(entry_args),
        },
    );
    block(
        vec_inner,
        inner_types,
        vec![],
        EffectfulOp::Branch {
            cond: EffOperand::Class(cond),
            cc: shape.cc,
            bb_true: vec_body,
            bb_false: vec_post,
            true_args: TermArgs::Classes(vec![]),
            false_args: TermArgs::Classes(vec![]),
        },
    );
    block(
        vec_body,
        vec![],
        body_ops,
        EffectfulOp::Jump {
            target: vec_inner,
            args: TermArgs::Classes(back_args),
        },
    );
    block(
        vec_post,
        vec![],
        post_ops,
        EffectfulOp::Jump {
            target: vec_outer,
            args: TermArgs::Classes(next),
        },
    );

    // The preheader entered the scalar nest; it now enters the vector one.
    match func.blocks[shape.preheader_idx].ops.last_mut() {
        Some(EffectfulOp::Jump { target, args }) if *target == shape.outer_id => {
            *target = vec_outer;
            let mut entry: Vec<ClassId> = args.class_ids().collect();
            entry.extend(entry_extra);
            *args = TermArgs::Classes(entry);
        }
        _ => return Err("the preheader does not jump to the header".into()),
    }
    func.blocks.extend(blocks);
    Ok(vec![vec_outer, vec_inner])
}
