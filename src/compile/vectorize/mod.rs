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
//! `vec_end == init` and control falls into the untouched loop. There is **no
//! over-read**: the last vector iteration ends where the scalar loop would
//! have stepped past it. A record whose highest field is not its last reads
//! those fields in the record after, so for one the vector loop leaves the
//! last iteration to the scalar loop, whose accesses bound what it read.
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
use super::dependence::{Access, window_conflict};
use super::indvar::{
    HeaderEdges, InductionVar, header_edges, induction_vars, loop_linear_form, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

mod group;
mod reduce;
mod translate;

use group::{Group, group_moves, groups_of, interleave};
use reduce::{Reduction, ReductionKind, horizontal, reductions_of};
use translate::{Translator, lane_of, offset};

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
        match vectorize_loop(func, egraph, &loop_info, &alias) {
            Ok((vec_header, done_how)) => {
                // The vector loop it made is a loop too, and already done.
                done.insert(vec_header);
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
/// way, tested against a constant and entered at a constant -- `i < limit`
/// counting up, `i >= limit` counting down.
///
/// The others are carried, not counted -- a bound, a base, an invariant. The
/// vector loop takes the same parameter list so it can hand every one of them
/// back on the way into the scalar loop.
struct Counter {
    class: ClassId,
    ty: Type,
    /// Which header parameter it is.
    param_idx: usize,
    init: i64,
    limit: i64,
    /// `1` or `-1`.
    step: i64,
}

impl Counter {
    /// The elements the loop visits, as `lo..hi`, in whichever order.
    fn range(&self) -> (i64, i64) {
        if self.step > 0 {
            (self.init, self.limit)
        } else {
            (self.limit, self.init + 1)
        }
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
    /// The counter value the vector loop runs while it is below (counting up)
    /// or at or above (counting down).
    vec_bound: i64,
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
) -> Result<(BlockId, String), String> {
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
        .ok_or("no counter stepped by one between constants")?;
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
                form: loop_linear_form(
                    egraph,
                    addr,
                    &iv,
                    &param_steps,
                    &loop_defined,
                    &mut inv_cache,
                ),
                bytes: i64::from(ty.bit_width() / 8),
                is_store,
            }
        })
        .collect();

    let groups = groups_of(&effects, &accesses, &iv, lanes)?;
    if let Some(why) = groups.iter().find_map(|g| group_moves(g, &effects)) {
        return Err(why.into());
    }
    if let Some(conflict) = window_conflict(&accesses, &iv, per_vector, alias, egraph) {
        return Err(format!("{conflict}"));
    }

    // At least one whole vector, or the vector loop is a test nothing passes.
    let stride = counter.step.abs();
    let (lo, hi) = counter.range();
    let iterations = (hi - lo + stride - 1) / stride;
    // A group that reads past its last member reads into the record after the
    // last iteration, which can be past the array: leave that iteration to the
    // scalar loop, whose own accesses then bound everything a vector read.
    let vectorizable = iterations - i64::from(groups.iter().any(Group::over_reads));
    if vectorizable < per_vector {
        return Err("fewer iterations than one vector holds".into());
    }
    let whole = (vectorizable / per_vector) * per_vector;
    // Where the vector loop stops: below this the counter has no whole vector
    // left. Counting up, a vector at `v` covers `v..v+L*stride` and runs while
    // `v < lo + whole * stride`. Counting down (by one) it covers `v-L+1..=v`
    // and runs while `v >= hi - whole + L - 1`. Either way the counter it
    // leaves with is the scalar loop's next `i`.
    let vec_bound = if counter.step > 0 {
        lo + whole * stride
    } else {
        hi - whole + per_vector - 1
    };
    let stores = groups
        .iter()
        .filter(|g| g.is_store)
        .map(|g| g.members.len())
        .sum::<usize>();
    let interleaved = groups.iter().filter(|g| g.fields > 1).count();
    let step = counter.step;
    let plan = Plan {
        counter,
        lanes,
        per_vector,
        groups,
        reductions,
        param_steps,
        loop_defined,
        vec_bound,
    };

    let header_id = func.blocks[loop_info.header_idx].id;
    let (vec_header, spliced) = splice(func, egraph, loop_info, &edges, &plan)?;
    Ok((
        vec_header,
        format!(
            "b{header_id}: {stores} store(s) and {} reduction(s) in {lanes:?} lanes, \
             {interleaved} interleaved record(s), elements {lo}..{hi} stepping {step}, \
             {whole} iterations vectorized{}",
            plan.reductions.len(),
            if spliced {
                ", with an induction vector"
            } else {
                ""
            },
        ),
    ))
}

/// The single header parameter the loop counts on, with the constants bounding
/// it.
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
    // The test that keeps the loop going, for the direction it counts.
    let keep_going = if iv.step > 0 {
        CondCode::Slt
    } else {
        CondCode::Sge
    };

    // `i < limit` or `i >= limit`, with the body on the taken side.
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
    if *cc != keep_going {
        return None;
    }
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
    if node.op != Op::Pure(PureOp::Icmp(keep_going)) {
        return None;
    }
    let lhs = egraph.unionfind.find_immutable(node.children[0]);
    if lhs != iv.class {
        return None;
    }
    let (limit, _) = egraph.get_constant(node.children[1])?;

    // The value the loop starts at, which fixes where the vector iterations end.
    let init_class = match func.blocks[preheader_idx].ops.last()? {
        EffectfulOp::Jump { args, .. } => args.class_ids().nth(param_idx)?,
        _ => return None,
    };
    let (init, _) = egraph.get_constant(init_class)?;

    Some(Counter {
        class: iv.class,
        ty,
        param_idx,
        init,
        limit,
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
        vec_bound,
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
    let induction = param(egraph, vec_header_id, param_types.len(), &Type::V128);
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
        induction,
        used_induction: false,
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

    // Each store group's values over lanes, then its addresses in the vector
    // header's terms. Every vector access takes its group's place in the body,
    // the order `dependence::window_conflict` proved a window may run in.
    let mut vec_stores = Vec::new();
    for g in groups.iter().filter(|g| g.is_store) {
        let mut values = Vec::new();
        for m in &g.members {
            let val = tr
                .of(egraph, m.value)
                .ok_or("a stored value that is not lane-wise")?;
            let addr = tr
                .scalar(egraph, m.addr)
                .ok_or("an address not in the header's terms")?;
            values.push((m, val, addr));
        }
        let store = |addr, val, ty| EffectfulOp::Store {
            addr: EffOperand::Class(addr),
            val: EffOperand::Class(val),
            ty,
        };
        if g.fields == 1 || g.is_whole() {
            // Whole vectors: the fields interleaved back into memory order.
            let mut fields = vec![values[0].1; g.fields];
            for &(m, val, _) in &values {
                fields[m.field] = val;
            }
            let start = tr
                .scalar(egraph, g.start)
                .ok_or("an address not in the header's terms")?;
            for (j, v) in interleave(egraph, lanes, fields).into_iter().enumerate() {
                let addr = offset(egraph, start, 16 * j as i64);
                vec_stores.push(((g.position(), j), store(addr, v, Type::V128)));
            }
        } else {
            // Some fields alone: each lane to its own record, in place.
            let record = (g.fields as i64) * i64::from(lanes.lane_bits() / 8);
            for &(m, val, addr) in &values {
                for k in 0..lanes.count() as usize {
                    let lane = lane_of(egraph, lanes, val, k);
                    let addr = offset(egraph, addr, record * k as i64);
                    vec_stores.push(((m.position, k), store(addr, lane, lanes.lane_type())));
                }
            }
        }
    }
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
    let used_induction = tr.used_induction;
    if used_induction && counter.step.abs() != 1 {
        return Err("a value that reads a counter stepping by more than one".into());
    }
    let mut placed = tr.effects;
    placed.extend(vec_stores);
    placed.sort_by_key(|&(key, _)| key);
    let body_ops: Vec<EffectfulOp> = placed.into_iter().map(|(_, op)| op).collect();

    // `vec_i < bound` counting up, `vec_i >= bound` counting down, leaving for
    // the scalar loop when it does not hold.
    let keep_going = if counter.step > 0 {
        CondCode::Slt
    } else {
        CondCode::Sge
    };
    let bound = constant(egraph, vec_bound, &counter.ty);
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
    if used_induction {
        param_types.push(Type::V128);
        let first = if counter.step > 0 {
            counter.init
        } else {
            counter.init - (per_vector - 1)
        };
        let start = lanes_add(lanes, lanes.splat_bits(first), lanes.iota_bits());
        preheader_extra.push(Translator::vec(egraph, VecOp::Const(start), &[]));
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
            to_scalar[r.param_idx] = match r.mask {
                Some(mask) => egraph.add(ENode {
                    op: Op::Pure(PureOp::And),
                    children: smallvec![combined, mask],
                }),
                None => combined,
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
    Ok((vec_header_id, used_induction))
}

/// Two constant vectors added lane by lane, wrapping in each lane.
fn lanes_add(lanes: Lanes, a: u128, b: u128) -> u128 {
    let bits = lanes.lane_bits();
    let mask = (1u128 << bits) - 1;
    (0..lanes.count()).fold(0, |acc, i| {
        let shift = i * bits;
        let lane = ((a >> shift) + (b >> shift)) & mask;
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
    }
}
