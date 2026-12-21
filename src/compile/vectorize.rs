//! Counted loops done a vector at a time.
//!
//! One shape, which the byte copy and the byte fill are both cases of: a loop
//! whose body is a straight-line chain of blocks, whose only effects are stores
//! `a[i] = f(...)` at a unit stride, and where every `f` is built from the
//! counter, values the loop does not change, constants and loads at the same
//! stride. Each store becomes a store of sixteen bytes, its value the same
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
//! have stepped past it.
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
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use super::alias::AliasInfo;
use super::dependence::{Access, window_conflict};
use super::indvar::{
    HeaderEdges, InductionVar, header_arg, header_edges, induction_vars, is_invariant,
    loop_linear_form, rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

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

/// A store the body makes, and the lane shape its element gives.
struct LaneStore {
    addr: ClassId,
    val: ClassId,
    lanes: Lanes,
    /// Where it is among the body's effects.
    position: usize,
}

/// A header parameter the loop only combines into: `p = p op g` on the back
/// edge, with `op` associative and commutative and `g` not reading `p`. Lanes
/// of `g` can then be combined into a vector of partial results, folded once
/// at the end, in whatever order the lanes give.
struct Reduction {
    param_idx: usize,
    ty: Type,
    combine: Combine,
    addend: ClassId,
    /// The constant each step's result is masked with, `p = (p op g) & mask`:
    /// for a sum, all ones below some bit, which makes it a sum modulo a power
    /// of two. Applied once, to the folded total.
    mask: Option<ClassId>,
    kind: ReductionKind,
}

/// The operation a reduction combines with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Combine {
    Add,
    And,
    Or,
    Xor,
}

impl Combine {
    fn of(op: &Op) -> Option<Self> {
        match op {
            Op::Pure(PureOp::Add) => Some(Combine::Add),
            Op::Pure(PureOp::And) => Some(Combine::And),
            Op::Pure(PureOp::Or) => Some(Combine::Or),
            Op::Pure(PureOp::Xor) => Some(Combine::Xor),
            _ => None,
        }
    }

    /// The lane value combining leaves the other operand alone with, which
    /// every accumulator lane starts at.
    fn identity(self) -> u128 {
        match self {
            Combine::And => u128::MAX,
            Combine::Add | Combine::Or | Combine::Xor => 0,
        }
    }

    fn lanes(self, lanes: Lanes) -> VecOp {
        match self {
            Combine::Add => VecOp::Add(lanes),
            Combine::And => VecOp::And,
            Combine::Or => VecOp::Or,
            Combine::Xor => VecOp::Xor,
        }
    }

    fn scalar(self) -> PureOp {
        match self {
            Combine::Add => PureOp::Add,
            Combine::And => PureOp::And,
            Combine::Or => PureOp::Or,
            Combine::Xor => PureOp::Xor,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReductionKind {
    /// `g` in the accumulator's own width, combined lane by lane.
    Lanes(Lanes),
    /// A sum of `g`, a byte zero-extended to the accumulator, the
    /// `(int)bytes[i]` of a checksum: summed sixteen at a time by `psadbw`
    /// against zero, which leaves each half's total in a 64-bit lane and never
    /// widens a byte.
    Bytes,
    /// A sum of `g`, a 16-bit value sign-extended to a 32-bit accumulator:
    /// eight at a time by `pmaddwd` against ones, which sums each adjacent
    /// pair into a 32-bit lane.
    Words,
}

impl Reduction {
    /// How many elements one vector covers.
    fn per_vector(&self) -> u32 {
        match self.kind {
            ReductionKind::Lanes(lanes) => lanes.count(),
            ReductionKind::Bytes => 16,
            ReductionKind::Words => 8,
        }
    }

    /// The lanes the accumulator vector is combined in.
    fn acc_lanes(&self) -> Lanes {
        match self.kind {
            ReductionKind::Lanes(lanes) => lanes,
            ReductionKind::Bytes => Lanes::I64x2,
            ReductionKind::Words => Lanes::I32x4,
        }
    }

    /// Whether the lanes it reads are narrower than its accumulator's, so a
    /// vector of them is summed into fewer, wider lanes.
    fn widens(&self) -> bool {
        !matches!(self.kind, ReductionKind::Lanes(_))
    }
}

/// `c` as `p op g`, with `g` the operand that is not `p`.
fn step_of(egraph: &EGraph, p: ClassId, c: ClassId) -> Option<(Combine, ClassId)> {
    let node = single_node(egraph, c)?;
    let combine = Combine::of(&node.op)?;
    let [a, b] = [node.children[0], node.children[1]].map(|k| egraph.unionfind.find_immutable(k));
    match (a == p, b == p) {
        (true, false) => Some((combine, b)),
        (false, true) => Some((combine, a)),
        _ => None,
    }
}

/// `c` as `(p op g) & mask` with `mask` a constant that commutes with
/// combining by `op`: any constant for a bitwise op, which works bit by bit, and
/// for a sum the low `k` bits, since the sum's low bits depend only on the
/// operands' low bits.
fn masked_step_of(egraph: &EGraph, p: ClassId, c: ClassId) -> Option<(Combine, ClassId, ClassId)> {
    let node = single_node(egraph, c)?;
    if node.op != Op::Pure(PureOp::And) {
        return None;
    }
    let [a, b] = [node.children[0], node.children[1]].map(|k| egraph.unionfind.find_immutable(k));
    let (inner, mask, value) = match (egraph.get_constant(a), egraph.get_constant(b)) {
        (None, Some((v, _))) => (a, b, v),
        (Some((v, _)), None) => (b, a, v),
        _ => return None,
    };
    let (combine, addend) = step_of(egraph, p, inner)?;
    let low_bits = value == -1 || (value > 0 && (value as u64 + 1).is_power_of_two());
    (combine != Combine::Add || low_bits).then_some((combine, addend, mask))
}

/// Every header parameter that is neither the counter nor carried unchanged,
/// as a reduction, or why one is not.
fn reductions_of(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
) -> Result<Vec<Reduction>, String> {
    let header = &func.blocks[loop_info.header_idx];
    let ivs: BTreeSet<usize> = induction_vars(func, egraph, loop_info)
        .into_iter()
        .map(|iv| iv.param_idx)
        .collect();
    let [latch] = loop_info.latches[..] else {
        return Err("more than one back edge".into());
    };
    let mut out = Vec::new();
    for (param_idx, ty) in header.param_types.iter().enumerate() {
        if ivs.contains(&param_idx) {
            continue;
        }
        let p = egraph
            .block_param_class(header.id, param_idx as u32)
            .ok_or("a header parameter with no class")?;
        let back = header_arg(func, latch, header.id, param_idx).ok_or("no back-edge value")?;
        let (combine, addend, mask) =
            match (step_of(egraph, p, back), masked_step_of(egraph, p, back)) {
                (Some((combine, addend)), _) => (combine, addend, None),
                (None, Some((combine, addend, mask))) => (combine, addend, Some(mask)),
                (None, None) => {
                    let op = single_node(egraph, back).map(|n| format!("{:?}", n.op));
                    return Err(format!(
                        "a recurrence by {}, which does not reassociate",
                        op.as_deref().unwrap_or("more than one operation")
                    ));
                }
            };
        let lanes = Lanes::of(ty).ok_or("a reduction of a non-integer")?;
        if !matches!(lanes, Lanes::I32x4 | Lanes::I64x2) {
            return Err("a reduction narrower than 32 bits".into());
        }
        // A sum of narrower elements is summed into wider lanes by the
        // instruction made for it, whatever the accumulator's width.
        let extended = single_node(egraph, addend).and_then(|n| {
            let &[narrow] = &n.children[..] else {
                return None;
            };
            let from = egraph
                .class(egraph.unionfind.find_immutable(narrow))
                .ty
                .clone();
            match (&n.op, from) {
                (Op::Pure(PureOp::Zext(_)), Type::I8) => Some((narrow, ReductionKind::Bytes)),
                (Op::Pure(PureOp::Sext(_)), Type::I16) if lanes == Lanes::I32x4 => {
                    Some((narrow, ReductionKind::Words))
                }
                _ => None,
            }
        });
        let (addend, kind) = match extended {
            Some(widening) if combine == Combine::Add => widening,
            _ => (addend, ReductionKind::Lanes(lanes)),
        };
        out.push(Reduction {
            param_idx,
            ty: ty.clone(),
            combine,
            addend,
            mask,
            kind,
        });
    }
    Ok(out)
}

/// The body's effects in the order they run, and its stores, if the loop has
/// the shape.
///
/// The body is a chain: from the header's taken successor, unconditional jumps
/// lead block by block back to the header, every block on the way in the loop
/// and taking no parameters, and the chain covers the whole loop. A frontend's
/// `for` is three such blocks -- test, body, increment. Anything that branches
/// is control flow inside the loop, and a store under an `if` is not a store
/// every lane makes.
fn body_of(
    func: &Function,
    loop_info: &LoopInfo,
) -> Result<(Vec<EffectfulOp>, Vec<LaneStore>), String> {
    let header = &func.blocks[loop_info.header_idx];
    if header.ops.len() != 1 {
        return Err("the header does more than test the counter".into());
    }
    let Some(EffectfulOp::Branch { bb_true, .. }) = header.ops.last() else {
        return Err("the header does not end in a branch".into());
    };
    let mut effects = Vec::new();
    let mut visited = BTreeSet::new();
    let mut at = *bb_true;
    while at != header.id {
        let idx = func
            .blocks
            .iter()
            .position(|b| b.id == at)
            .ok_or("a jump to a block that does not exist")?;
        let block = &func.blocks[idx];
        if !loop_info.body.contains(&idx) || !visited.insert(idx) || !block.param_types.is_empty() {
            return Err("the body is not one straight-line chain of blocks".into());
        }
        let Some(EffectfulOp::Jump { target, .. }) = block.ops.last() else {
            return Err("the body branches".into());
        };
        effects.extend(block.ops[..block.ops.len() - 1].iter().cloned());
        at = *target;
    }
    if visited.len() + 1 != loop_info.body.len() {
        return Err("the loop has blocks off the body's chain".into());
    }

    let mut stores = Vec::new();
    for (position, op) in effects.iter().enumerate() {
        match op {
            EffectfulOp::Store { addr, val, ty } => {
                let lanes = Lanes::of(ty).ok_or_else(|| format!("a {ty:?} store"))?;
                stores.push(LaneStore {
                    addr: addr.class(),
                    val: val.class(),
                    lanes,
                    position,
                });
            }
            EffectfulOp::Load { .. } => {}
            other => return Err(format!("the body has a {other:?}")),
        }
    }
    Ok((effects, stores))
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
    let (effects, stores) = body_of(func, loop_info)?;
    let reductions = reductions_of(func, egraph, loop_info)?;
    if stores.is_empty() && reductions.is_empty() {
        return Err("the body neither stores nor sums".into());
    }
    // One vector iteration has to cover the same iterations for every store
    // and every sum, which fixes the lane width the whole body is said in.
    let per_vectors: BTreeSet<u32> = stores
        .iter()
        .map(|s| s.lanes.count())
        .chain(reductions.iter().map(Reduction::per_vector))
        .collect();
    let [per_vector] = per_vectors.into_iter().collect::<Vec<_>>()[..] else {
        return Err("stores or sums of different widths, which no one vector step covers".into());
    };
    let lanes = Lanes::ALL
        .into_iter()
        .find(|l| l.count() == per_vector)
        .expect("a count some lane width has");
    let elem_bytes = i64::from(lanes.lane_bits() / 8);
    // Elements per iteration. At 2 only a sum of loads is done: a vector is
    // read whole and every lane summed, and the fold at the exit takes the even
    // lanes alone. A store would be a scatter, and a byte sum's `psadbw` sums
    // every byte it is given.
    let stride = counter.step.abs();
    if stride == 2 && (!stores.is_empty() || reductions.iter().any(Reduction::widens)) {
        return Err("a stride-2 loop that does more than sum loads".into());
    }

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

    // A vector access covers one element per lane, so every store and every
    // load in the lane width moves one element per iteration.
    let element_steps =
        |position: usize| accesses[position].per_iteration(&iv) == Some(elem_bytes * counter.step);
    if stores.iter().any(|s| !element_steps(s.position)) {
        return Err("a store whose address does not step one element".into());
    }
    let loads: BTreeMap<ClassId, (ClassId, usize)> = effects
        .iter()
        .enumerate()
        .filter_map(|(position, op)| match op {
            EffectfulOp::Load { addr, result, ty } if Lanes::of(ty) == Some(lanes) => Some((
                egraph.unionfind.find_immutable(result.class()),
                (addr.class(), position),
            )),
            _ => None,
        })
        .collect();
    if loads
        .values()
        .any(|&(_, position)| !element_steps(position))
    {
        return Err("a load whose address does not step one element".into());
    }

    // Iterations per vector: a vector holds `L` elements, `stride` apart.
    let per_vector = i64::from(per_vector) / stride;
    if let Some(conflict) = window_conflict(&accesses, &iv, per_vector, alias, egraph) {
        return Err(format!("{conflict}"));
    }

    // At least one whole vector, or the vector loop is a test nothing passes.
    let (lo, hi) = counter.range();
    let iterations = (hi - lo + stride - 1) / stride;
    // At stride 2 a vector reads one element past the iteration it ends on,
    // and on the last iteration that element can be past the array: leave it
    // to the scalar loop.
    let vectorizable = if stride == 2 {
        iterations - 1
    } else {
        iterations
    };
    if vectorizable < per_vector {
        return Err("fewer iterations than one vector holds".into());
    }
    let whole = (vectorizable / per_vector) * per_vector;
    // Where the vector loop stops: below this the counter has no whole vector
    // left. Counting up, a vector at `v` covers `v..v+L` and runs while
    // `v < lo + whole * stride`. Counting down it covers `v-L+1..=v` and runs
    // while `v >= hi - whole + L - 1`. Either way the counter it leaves with
    // is the scalar loop's next `i`.
    let vec_bound = if counter.step > 0 {
        lo + whole * stride
    } else {
        hi - whole + per_vector - 1
    };

    let header_id = func.blocks[loop_info.header_idx].id;
    let (vec_header, spliced) = splice(
        func,
        egraph,
        loop_info,
        &edges,
        &counter,
        lanes,
        per_vector,
        &stores,
        &reductions,
        &loads,
        &param_steps,
        &loop_defined,
        vec_bound,
    )?;
    Ok((
        vec_header,
        format!(
            "b{header_id}: {} store(s) and {} reduction(s) in {lanes:?} lanes, elements {lo}..{hi} \
             stepping {}, {whole} iterations vectorized{}",
            stores.len(),
            reductions.len(),
            counter.step,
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

/// A scalar value of the body, said over lanes.
///
/// `of` answers with the vector whose lane `k` is the scalar's value at
/// iteration `i + k`, or `None` when the expression holds something that is
/// not lane-wise in the store's width (see the module docs). Loads become
/// vector loads appended to `effects`, in the order the body made them.
struct Translator<'a> {
    lanes: Lanes,
    counter: ClassId,
    /// The vector header's induction vector, `{i, ..., i+L-1}`.
    induction: ClassId,
    used_induction: bool,
    /// The scalar header's parameters, as the vector header's.
    substitution: &'a BTreeMap<ClassId, ClassId>,
    /// Each load the body makes: its result class, its address and where it is
    /// among the body's effects.
    loads: &'a BTreeMap<ClassId, (ClassId, usize)>,
    param_steps: &'a BTreeMap<ClassId, i64>,
    loop_defined: &'a BTreeSet<ClassId>,
    invariant_cache: HashMap<ClassId, bool>,
    rebuild_memo: HashMap<ClassId, Option<ClassId>>,
    memo: HashMap<ClassId, Option<ClassId>>,
    /// The vector loads, each with its scalar load's position in the body.
    effects: Vec<(usize, EffectfulOp)>,
}

impl Translator<'_> {
    fn vec(egraph: &mut EGraph, op: VecOp, children: &[ClassId]) -> ClassId {
        egraph.add(ENode {
            op: Op::Pure(PureOp::Vec(op)),
            children: children.iter().copied().collect(),
        })
    }

    /// `c` in the vector header's terms, for a value the vector body names
    /// directly (an address, an invariant).
    fn scalar(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        rebuild_at_entry(
            egraph,
            c,
            self.substitution,
            self.loop_defined,
            &mut self.rebuild_memo,
        )
    }

    fn of(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let c = egraph.unionfind.find_immutable(c);
        if let Some(&done) = self.memo.get(&c) {
            return done;
        }
        let result = self.translate(egraph, c);
        self.memo.insert(c, result);
        result
    }

    fn translate(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let lanes = self.lanes;
        let ty = egraph.class(c).ty.clone();
        // Narrower than a lane, the value's low bits are not the lane's.
        if !ty.is_integer() || ty.bit_width() < lanes.lane_bits() {
            return None;
        }
        if c == self.counter {
            self.used_induction = true;
            return Some(self.induction);
        }
        if let Some((k, _)) = egraph.get_constant(c) {
            return Some(Self::vec(egraph, VecOp::Const(lanes.splat_bits(k)), &[]));
        }
        if let Some(&(addr, position)) = self.loads.get(&c) {
            let addr = self.scalar(egraph, addr)?;
            let uid = egraph.fresh_effect_uid();
            let result = egraph.add(ENode {
                op: Op::Pseudo(PseudoOp::LoadResult(uid, Type::V128)),
                children: smallvec![],
            });
            self.effects.push((
                position,
                EffectfulOp::Load {
                    addr: EffOperand::Class(addr),
                    ty: Type::V128,
                    result: EffOperand::Class(result),
                },
            ));
            return Some(result);
        }
        if is_invariant(
            egraph,
            c,
            self.param_steps,
            self.loop_defined,
            &mut self.invariant_cache,
        ) {
            let scalar = self.scalar(egraph, c)?;
            return Some(Self::vec(egraph, VecOp::Splat(lanes), &[scalar]));
        }

        let node = single_node(egraph, c)?.clone();
        let child = |k: usize| node.children[k];
        let binary = match node.op {
            Op::Pure(PureOp::Add) => Some(VecOp::Add(lanes)),
            Op::Pure(PureOp::Sub) => Some(VecOp::Sub(lanes)),
            Op::Pure(PureOp::And) => Some(VecOp::And),
            Op::Pure(PureOp::Or) => Some(VecOp::Or),
            Op::Pure(PureOp::Xor) => Some(VecOp::Xor),
            // SSE2 multiplies only 16-bit lanes; any other width needs a
            // constant factor, which the e-graph turns into shifts and adds.
            Op::Pure(PureOp::Mul)
                if lanes == Lanes::I16x8
                    || egraph.get_constant(child(0)).is_some()
                    || egraph.get_constant(child(1)).is_some() =>
            {
                Some(VecOp::Mul(lanes))
            }
            _ => None,
        };
        if let Some(op) = binary {
            let a = self.of(egraph, child(0))?;
            let b = self.of(egraph, child(1))?;
            return Some(Self::vec(egraph, op, &[a, b]));
        }
        match node.op {
            Op::Pure(PureOp::Shl) => {
                let (n, _) = egraph.get_constant(child(1))?;
                let n = u32::try_from(n).ok()?;
                if n >= lanes.lane_bits() {
                    return Some(Self::vec(egraph, VecOp::Const(0), &[]));
                }
                let a = self.of(egraph, child(0))?;
                Some(Self::vec(egraph, VecOp::Shl(lanes, n as u8), &[a]))
            }
            // The lane is the low bits of the result, which a truncation or
            // an extension from at least the lane's width leaves alone. A
            // narrower operand fails the width check on the recursion.
            Op::Pure(PureOp::Trunc(_) | PureOp::Sext(_) | PureOp::Zext(_)) => {
                self.of(egraph, child(0))
            }
            _ => None,
        }
    }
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
    counter: &Counter,
    lanes: Lanes,
    per_vector: i64,
    stores: &[LaneStore],
    reductions: &[Reduction],
    loads: &BTreeMap<ClassId, (ClassId, usize)>,
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    vec_bound: i64,
) -> Result<(BlockId, bool), String> {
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
    let mut tr = Translator {
        lanes,
        counter: counter.class,
        induction,
        used_induction: false,
        substitution: &substitution,
        loads,
        param_steps,
        loop_defined,
        invariant_cache: HashMap::new(),
        rebuild_memo: HashMap::new(),
        memo: HashMap::new(),
        effects: Vec::new(),
    };

    // Each store's value over lanes, then its address in the vector header's
    // terms. Every vector access takes its scalar one's place in the body, the
    // order `dependence::window_conflict` proved a window may run in.
    let mut vec_stores = Vec::new();
    for s in stores {
        let val = tr
            .of(egraph, s.val)
            .ok_or("a stored value that is not lane-wise")?;
        let addr = tr
            .scalar(egraph, s.addr)
            .ok_or("an address not in the header's terms")?;
        vec_stores.push((
            s.position,
            EffectfulOp::Store {
                addr: EffOperand::Class(addr),
                val: EffOperand::Class(val),
                ty: Type::V128,
            },
        ));
    }
    // Each reduction's next accumulator: this vector's worth of the addend,
    // combined lane by lane, or summed into wider lanes first.
    let mut next_accs = Vec::new();
    for (k, r) in reductions.iter().enumerate() {
        let addend = tr
            .of(egraph, r.addend)
            .ok_or("a reduced value that is not lane-wise")?;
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
    placed.sort_by_key(|&(position, _)| position);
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
                counter.step.abs() == 2,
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

/// Every lane of `v` combined by `combine`, or its even lanes alone, as a
/// scalar of the lane type: fold the high half onto the low with a dword
/// shuffle, until one lane holds it. The even lanes are what is left before the
/// last fold, which would combine each odd lane with its even neighbour.
fn horizontal(
    egraph: &mut EGraph,
    combine: Combine,
    lanes: Lanes,
    even_only: bool,
    v: ClassId,
) -> ClassId {
    // `0x4E` swaps the two quadwords; `0xB1` swaps the dwords within each.
    let shuffles: &[u8] = match lanes {
        Lanes::I64x2 => &[0x4E],
        Lanes::I32x4 => &[0x4E, 0xB1],
        Lanes::I16x8 | Lanes::I8x16 => {
            unreachable!("reductions_of admits only 32- and 64-bit accumulators")
        }
    };
    let shuffles = &shuffles[..shuffles.len() - usize::from(even_only)];
    let mut acc = v;
    for &imm in shuffles {
        let swapped = Translator::vec(egraph, VecOp::Shuffle32(imm), &[acc]);
        acc = Translator::vec(egraph, combine.lanes(lanes), &[acc, swapped]);
    }
    Translator::vec(egraph, VecOp::Extract0(lanes), &[acc])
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
