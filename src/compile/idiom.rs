//! Memory idioms: a byte loop that copies or fills, done sixteen bytes at a
//! time.
//!
//! Two shapes, both of them a single `I8` store per iteration at a unit stride:
//! one fed by a load at the same stride (`dst[i] = src[i]`), and one fed by a
//! value the loop does not change (`dst[i] = c`). Nothing else -- this is idiom
//! recognition rather than a loop vectorizer, and the dependence analysis a
//! general one needs is exactly what these two shapes do not have.
//!
//! # The rewrite leaves the original loop alone
//!
//! A vector loop is spliced in front of it and the scalar one runs whatever is
//! left:
//!
//! ```text
//! vec_end = init + ((n - init) / 16) * 16
//!
//! preheader:  jump vec_header(init)          // was: jump header(init)
//! vec_header: branch Slt (vec_iv < vec_end) -> vec_body / header(vec_iv)
//! vec_body:   store V128 [b + vec_iv], load V128 [a + vec_iv]
//!             jump vec_header(vec_iv + 16)
//! ```
//!
//! Three things fall out of that shape rather than being handled. The **scalar
//! tail is free**: the original header still tests `i < n` and now receives
//! `vec_end`, so it runs the `(n - init) % 16` iterations the vector loop did
//! not. A trip count **below sixteen needs no special case**: `vec_end == init`,
//! the first test fails, and control falls into an untouched loop. And there is
//! **no over-read**, because the last vector iteration starts at `vec_end - 16`
//! and touches only bytes the scalar loop touched -- so no pass here has to know
//! how big either buffer is.
//!
//! # Why it runs before LICM
//!
//! A fill broadcasts its byte into all sixteen lanes, which is loop-invariant
//! work that belongs in the preheader. Running ahead of LICM is what puts it
//! there, rather than four instructions per iteration of a loop that has four
//! iterations.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;

use super::alias::AliasInfo;
use super::indvar::{
    affine_step, header_edges, induction_vars, is_invariant, rebuild_at_entry, single_node,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

/// Bytes one vector iteration moves.
const LANES: i64 = 16;

/// A byte in all eight positions of a quadword, which `punpcklqdq` then puts in
/// both lanes.
const BYTE_SPREAD: i64 = 0x0101_0101_0101_0101;

/// What one iteration of the loop body does.
enum Idiom {
    /// A load feeding a store, both at a unit stride.
    Copy {
        load_addr: ClassId,
        store_addr: ClassId,
    },
    /// A store of a value the loop does not change.
    Fill { store_addr: ClassId, val: ClassId },
}

impl Idiom {
    fn store_addr(&self) -> ClassId {
        match self {
            Idiom::Copy { store_addr, .. } | Idiom::Fill { store_addr, .. } => *store_addr,
        }
    }
}

/// Rewrite every byte copy and byte fill in the function, returning how many.
pub fn run_idiom(func: &mut Function, egraph: &mut EGraph) -> usize {
    let trace = crate::trace::is_enabled("idiom") && crate::trace::fn_matches(&func.name);
    let alias = AliasInfo::new();
    let mut count = 0usize;

    // Innermost first, as strength reduction does: `detect_loops` orders headers
    // by RPO position, so a nested loop's header follows the one containing it.
    // The loops are re-detected whenever a block was added -- a rewrite adds
    // two, and `vectorize` can insert a preheader before it declines -- and
    // only then, since nothing else here changes a block. Re-detecting per loop
    // made this pass a fifth of a large compile.
    let mut done: BTreeSet<BlockId> = BTreeSet::new();
    let mut loops = detect_loops(func);
    while let Some(loop_info) = loops
        .iter()
        .rev()
        .find(|l| !done.contains(&func.blocks[l.header_idx].id))
        .cloned()
    {
        done.insert(func.blocks[loop_info.header_idx].id);
        let blocks_before = func.blocks.len();
        if vectorize(func, egraph, &loop_info, &alias, trace) {
            count += 1;
        }
        if func.blocks.len() != blocks_before {
            loops = detect_loops(func);
        }
    }

    if trace {
        eprintln!("[idiom] fn={}: {count} loop(s) vectorized", func.name);
    }
    count
}

/// The loop's counter: the one header parameter that moves, stepped by one,
/// tested against a constant and entered at a constant.
///
/// The others are carried, not counted -- a bound, a base, a fill's byte. The
/// vector loop takes the same parameter list so it can hand every one of them
/// back on the way into the scalar loop.
struct Counter {
    class: ClassId,
    ty: Type,
    /// Which header parameter it is.
    param_idx: usize,
    init: i64,
    limit: i64,
}

fn vectorize(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    alias: &AliasInfo,
    trace: bool,
) -> bool {
    // The entry block has no predecessor outside the loop, so there is nowhere
    // to enter a vector loop from.
    if loop_info.header_idx == 0 {
        return false;
    }
    let Some(edges) = header_edges(func, egraph, loop_info) else {
        return false;
    };
    let Some(counter) = counter_of(func, egraph, loop_info, edges.preheader_idx) else {
        return false;
    };
    let Some(idiom) = body_idiom(func, egraph, loop_info) else {
        return false;
    };

    // Unit stride on every address, which is what makes sixteen consecutive
    // iterations sixteen consecutive bytes.
    let block_params = egraph.block_param_classes();
    let loop_defined = collect_loop_defined_classes(func, egraph, &loop_info.body, &block_params);
    let param_steps = header_param_steps(func, egraph, loop_info, &block_params);
    let iv = super::indvar::InductionVar {
        class: counter.class,
        step: 1,
    };
    let mut inv_cache = HashMap::new();
    let mut step_cache = HashMap::new();
    let mut unit_stride = |c: ClassId, egraph: &EGraph| {
        affine_step(
            egraph,
            c,
            &iv,
            &param_steps,
            &loop_defined,
            &mut inv_cache,
            &mut step_cache,
            0,
        ) == Some(1)
    };
    match &idiom {
        Idiom::Copy {
            load_addr,
            store_addr,
        } => {
            if !unit_stride(*load_addr, egraph) || !unit_stride(*store_addr, egraph) {
                return false;
            }
            // Sixteen bytes at a time is a different answer from one byte at a
            // time when the two ranges overlap.
            if alias.may_alias(*load_addr, *store_addr, egraph) {
                return false;
            }
        }
        Idiom::Fill { store_addr, .. } => {
            if !unit_stride(*store_addr, egraph) {
                return false;
            }
        }
    }

    // At least one whole vector, or the vector loop is a test nothing passes.
    let Some(iterations) = counter.limit.checked_sub(counter.init) else {
        return false;
    };
    if iterations < LANES {
        return false;
    }
    let vec_end = counter.init + (iterations / LANES) * LANES;

    if !splice_vector_loop(func, egraph, loop_info, &edges, &counter, &idiom, vec_end) {
        return false;
    }

    if trace {
        let what = match idiom {
            Idiom::Copy { .. } => "copy",
            Idiom::Fill { .. } => "fill",
        };
        eprintln!(
            "[idiom] fn={}: b{} is a byte {what} of {iterations}, vectorized to {vec_end} \
             with {} scalar iteration(s) left",
            func.name,
            func.blocks[loop_info.header_idx].id,
            counter.limit - vec_end,
        );
    }
    true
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

    // Every parameter is either the counter or something the loop carries
    // unchanged. One that is neither -- an accumulator, a second index -- is a
    // recurrence the vector loop would have to reproduce, and it does not.
    let block_params = egraph.block_param_classes();
    let ivs = induction_vars(func, egraph, loop_info, &block_params);
    if ivs.len() != header.param_types.len() {
        return None;
    }
    if ivs.iter().filter(|iv| iv.step != 0).count() != 1 {
        return None;
    }
    let iv = ivs.iter().find(|iv| iv.step == 1)?;
    let header_id = header.id;
    let param_idx = (0..header.param_types.len()).find(|&i| {
        block_params
            .get(&(header_id, i as u32))
            .is_some_and(|&c| egraph.unionfind.find_immutable(c) == iv.class)
    })?;
    let ty = header.param_types[param_idx].clone();

    // `i < limit`, with the body on the taken side.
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
    if *cc != CondCode::Slt {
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
    if !matches!(node.op, Op::Pure(PureOp::Icmp(CondCode::Slt))) {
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
    })
}

/// The one thing the body does per iteration, or `None` if it does anything
/// else.
fn body_idiom(func: &Function, egraph: &EGraph, loop_info: &LoopInfo) -> Option<Idiom> {
    let mut load: Option<(ClassId, ClassId)> = None;
    let mut store: Option<(ClassId, ClassId)> = None;
    for &block_idx in &loop_info.body {
        let block = &func.blocks[block_idx];
        for op in &block.ops[..block.ops.len().saturating_sub(1)] {
            match op {
                EffectfulOp::Load { addr, ty, result } if *ty == Type::I8 => {
                    if load.replace((addr.class(), result.class())).is_some() {
                        return None;
                    }
                }
                EffectfulOp::Store { addr, val, ty } if *ty == Type::I8 => {
                    if store.replace((addr.class(), val.class())).is_some() {
                        return None;
                    }
                }
                // A call, a wider access, or a second effect of any kind: not
                // one of the two shapes.
                _ => return None,
            }
        }
    }
    let (store_addr, val) = store?;

    match load {
        Some((load_addr, result)) => {
            // The stored value must be the loaded one and nothing derived from
            // it: a widening or a mask is a different loop.
            if egraph.unionfind.find_immutable(val) != egraph.unionfind.find_immutable(result) {
                return None;
            }
            Some(Idiom::Copy {
                load_addr,
                store_addr,
            })
        }
        None => {
            let block_params = egraph.block_param_classes();
            let loop_defined =
                collect_loop_defined_classes(func, egraph, &loop_info.body, &block_params);
            let param_steps = header_param_steps(func, egraph, loop_info, &block_params);
            let mut cache = HashMap::new();
            if !is_invariant(egraph, val, &param_steps, &loop_defined, &mut cache) {
                return None;
            }
            Some(Idiom::Fill { store_addr, val })
        }
    }
}

/// Every header parameter against the constant its back edges add, which is what
/// tells the step and invariance queries which values the loop moves.
fn header_param_steps(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    block_params: &BTreeMap<(BlockId, u32), ClassId>,
) -> BTreeMap<ClassId, i64> {
    induction_vars(func, egraph, loop_info, block_params)
        .into_iter()
        .map(|iv| (iv.class, iv.step))
        .collect()
}

/// Put a vector loop between the preheader and the header.
fn splice_vector_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    edges: &super::indvar::HeaderEdges,
    counter: &Counter,
    idiom: &Idiom,
    vec_end: i64,
) -> bool {
    let header_id = func.blocks[loop_info.header_idx].id;
    let param_types = func.blocks[loop_info.header_idx].param_types.clone();
    let vec_header_id = func.fresh_block_id();
    let vec_body_id = func.fresh_block_id();

    // The vector header states the same parameters as the scalar one, so its
    // exit edge can hand every one of them back. Each expression the body names
    // is rebuilt against them: an address in terms of the vector counter, a
    // fill's byte in terms of the parameter that carries it here.
    let header_params = egraph.block_param_classes();
    let vec_params: Vec<ClassId> = param_types
        .iter()
        .enumerate()
        .map(|(idx, ty)| {
            egraph.add(ENode {
                op: Op::Pure(PureOp::BlockParam(vec_header_id, idx as u32, ty.clone())),
                children: smallvec![],
            })
        })
        .collect();
    let mut substitution = BTreeMap::new();
    for (idx, &vec_param) in vec_params.iter().enumerate() {
        if let Some(&scalar) = header_params.get(&(header_id, idx as u32)) {
            substitution.insert(egraph.unionfind.find_immutable(scalar), vec_param);
        }
    }
    let vec_iv = vec_params[counter.param_idx];
    let mut memo = HashMap::new();
    // Every expression the vector body names, said in the vector header's terms.
    // A value naming a parameter of some other block cannot be, and that is the
    // one thing checked here rather than during recognition: the substitution
    // does not exist until the vector header does.
    let mut at_vec_iv =
        |egraph: &mut EGraph, c: ClassId| rebuild_at_entry(egraph, c, &substitution, &mut memo);

    let Some(store_addr) = at_vec_iv(egraph, idiom.store_addr()) else {
        return false;
    };
    let body_ops = match idiom {
        Idiom::Copy { load_addr, .. } => {
            let Some(addr) = at_vec_iv(egraph, *load_addr) else {
                return false;
            };
            let uid = fresh_uid(egraph);
            let result = egraph.add(ENode {
                op: Op::Pseudo(PseudoOp::LoadResult(uid, Type::V128)),
                children: smallvec![],
            });
            vec![
                EffectfulOp::Load {
                    addr: EffOperand::Class(addr),
                    ty: Type::V128,
                    result: EffOperand::Class(result),
                },
                EffectfulOp::Store {
                    addr: EffOperand::Class(store_addr),
                    val: EffOperand::Class(result),
                    ty: Type::V128,
                },
            ]
        }
        Idiom::Fill { val, .. } => {
            let Some(val) = at_vec_iv(egraph, *val) else {
                return false;
            };
            let lanes = broadcast_byte(egraph, val);
            vec![EffectfulOp::Store {
                addr: EffOperand::Class(store_addr),
                val: EffOperand::Class(lanes),
                ty: Type::V128,
            }]
        }
    };

    // `vec_iv < vec_end`, leaving for the scalar loop when it does not hold.
    let end = egraph.add(ENode {
        op: Op::Pure(PureOp::Iconst(vec_end, counter.ty.clone())),
        children: smallvec![],
    });
    let cond = egraph.add(ENode {
        op: Op::Pure(PureOp::Icmp(CondCode::Slt)),
        children: smallvec![vec_iv, end],
    });
    let mut vec_header = BasicBlock::new(vec_header_id, param_types);
    vec_header.ops.push(EffectfulOp::Branch {
        cond: EffOperand::Class(cond),
        cc: CondCode::Slt,
        bb_true: vec_body_id,
        bb_false: header_id,
        true_args: TermArgs::Classes(vec![]),
        false_args: TermArgs::Classes(vec_params.clone()),
    });

    let stride = egraph.add(ENode {
        op: Op::Pure(PureOp::Iconst(LANES, counter.ty.clone())),
        children: smallvec![],
    });
    let next = egraph.add(ENode {
        op: Op::Pure(PureOp::Add),
        children: smallvec![vec_iv, stride],
    });
    // The counter advances by a vector; everything beside it rides round again.
    let mut back_args = vec_params;
    back_args[counter.param_idx] = next;
    let mut vec_body = BasicBlock::new(vec_body_id, vec![]);
    vec_body.ops.extend(body_ops);
    vec_body.ops.push(EffectfulOp::Jump {
        target: vec_header_id,
        args: TermArgs::Classes(back_args),
    });

    // The preheader entered the scalar loop; it now enters the vector one with
    // the same starting value, and the vector loop's exit enters the scalar one.
    if let Some(EffectfulOp::Jump { target, .. }) = func.blocks[edges.preheader_idx].ops.last_mut()
        && *target == header_id
    {
        *target = vec_header_id;
    }

    func.blocks.push(vec_header);
    func.blocks.push(vec_body);
    true
}

/// A byte in all sixteen lanes.
///
/// The multiply is what spreads it across a quadword, `movq` puts that in the
/// low half of an XMM register and `punpcklqdq` duplicates the half. Every step
/// is loop-invariant, so LICM lifts the whole of it into the preheader.
fn broadcast_byte(egraph: &mut EGraph, val: ClassId) -> ClassId {
    let byte = zero_extend_to_i64(egraph, val);
    let spread = egraph.add(ENode {
        op: Op::Pure(PureOp::Iconst(BYTE_SPREAD, Type::I64)),
        children: smallvec![],
    });
    let quad = egraph.add(ENode {
        op: Op::Pure(PureOp::Mul),
        children: smallvec![byte, spread],
    });
    let low = egraph.add(ENode {
        op: Op::Mach(MachOp::X86Bitcast {
            from: Type::I64,
            to: Type::V128,
        }),
        children: smallvec![quad],
    });
    egraph.add(ENode {
        op: Op::Mach(MachOp::X86Punpcklqdq),
        children: smallvec![low],
    })
}

/// The low byte of `val` in a 64-bit value, with the rest zero.
///
/// A store of an `I8` reads one byte whatever width the value arrives in, so
/// the upper bits are the caller's business here rather than the store's: they
/// would otherwise reach the other seven lanes.
fn zero_extend_to_i64(egraph: &mut EGraph, val: ClassId) -> ClassId {
    let canon = egraph.unionfind.find_immutable(val);
    let ty = egraph.classes[canon.0 as usize].ty.clone();
    let widened = if ty == Type::I64 {
        canon
    } else {
        egraph.add(ENode {
            op: Op::Pure(PureOp::Zext(Type::I64)),
            children: smallvec![canon],
        })
    };
    let mask = egraph.add(ENode {
        op: Op::Pure(PureOp::Iconst(0xff, Type::I64)),
        children: smallvec![],
    });
    egraph.add(ENode {
        op: Op::Pure(PureOp::And),
        children: smallvec![widened, mask],
    })
}

/// A load-result id no other placeholder in the graph holds.
fn fresh_uid(egraph: &EGraph) -> u32 {
    let mut max = 0u32;
    for class in &egraph.classes {
        for node in &class.nodes {
            if let Op::Pseudo(PseudoOp::LoadResult(uid, _) | PseudoOp::CallResult(uid, _)) = node.op
            {
                max = max.max(uid);
            }
        }
    }
    max + 1
}
