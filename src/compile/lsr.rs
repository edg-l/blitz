//! Loop strength reduction: an address recomputed from the induction variable
//! becomes a pointer the loop already carries.
//!
//! A subscript compiles to `base + sext(index) * scale`, and every part of it
//! is re-evaluated each iteration even though only the index moved. Over the
//! innermost loop bodies of the 24 `live` kernels that is 204 of 1784
//! instructions: frame-address `lea`s, index sign-extensions, and the multiply
//! that scales the subscript.
//!
//! **Hoisting is the wrong tool and has been measured losing three times.** The
//! invariant part of `base + (i*n + k)*4` is a value that would then be live
//! across the whole body, and the loop that recomputes the most is the loop with
//! the fewest registers to spare. Strength reduction is structurally different:
//! the address becomes a header parameter stepped by a constant on the back
//! edge, so it replaces a value the loop already carries -- the induction
//! variable's own recurrence -- rather than adding one.
//!
//! # What it recognizes
//!
//! A header parameter that every back edge passes back as `param + c` is an
//! induction variable with step `c`. An address is *affine* in it when the
//! per-iteration change of the whole expression is a compile-time constant --
//! [`affine_step`] is that analysis, and it walks `add`/`sub`/`mul` by a
//! constant/`shl` by a constant/`sext`, treating every loop-invariant class as
//! step 0. A runtime-invariant step (`b[k*n + j]`, which advances by `n*4`) is
//! not reduced: the increment would be a register the loop does not otherwise
//! need.
//!
//! # What it needs from the rest of the backend
//!
//! The pointer replaces a recurrence only if two things hold outside this
//! pass, and both are what kept it off until they did:
//!
//! 1. **An outer loop's value is available on entry.** `a[i*32 + j]` names `i`,
//!    the outer header's parameter; [`rebuild_at_entry`] keeps a value defined
//!    outside the loop as it is, since its definition dominates the preheader.
//! 2. **The pointer's update shares its register.** `p + 4` extracts as `lea`,
//!    and its result may take the register of `p` when `p` dies there
//!    (`Op::reads_operands_before_writing`); without that every back edge paid
//!    `lea` and a copy.
//!
//! Addresses that step alike and differ by a constant share one pointer
//! ([`group_by_base`]), and a loop whose index then feeds only its own exit
//! test has the test moved onto a pointer and the index removed
//! ([`replace_exit_test`]).
//!
//! # Why the sign extension is safe to step through
//!
//! `sext(idx + 1)` is `sext(idx) + 1` for every `idx` except `i32::MAX`, where
//! the recurrence and the recomputation part company. They part company on an
//! address: at that point the recomputed one is `base - 8GB`, which is outside
//! every object a program can have addressed from `base`, so a program that can
//! tell the two apart has already read or written out of bounds. This is the
//! only assumption the pass makes, and it is about the *address*, not about the
//! index arithmetic in general.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use super::barrier::terminator_edges_mut;
use super::indvar::{
    HeaderEdges, InductionVar, affine_step, entry_values, header_edges, induction_vars,
    is_invariant, rebuild_at_entry, single_node,
};
use super::licm::{ExtraRoots, LoopInfo, collect_loop_defined_classes, detect_loops};

/// Run loop strength reduction over every natural loop, innermost first.
///
/// A loop whose exit test is moved onto a pointer needs the pointer's limit
/// computed once, in the preheader; it is added to `extra_roots` there, which
/// is how LICM places what it hoists.
pub fn run_lsr(func: &mut Function, egraph: &mut EGraph, extra_roots: &mut ExtraRoots) {
    let loops = detect_loops(func);
    if loops.is_empty() {
        return;
    }

    let trace = crate::trace::is_enabled("lsr") && crate::trace::fn_matches(&func.name);
    let mut reduced = 0usize;

    // Innermost first: `detect_loops` orders headers by RPO position, so a
    // nested loop's header follows the one that contains it.
    for loop_info in loops.iter().rev() {
        reduced += reduce_loop(func, egraph, loop_info, extra_roots, trace);
    }

    if trace {
        eprintln!("[lsr] fn={}: {reduced} address(es) reduced", func.name);
    }
}

/// Reduce one loop, returning how many addresses it turned into pointers.
fn reduce_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    extra_roots: &mut ExtraRoots,
    trace: bool,
) -> usize {
    // The entry block has no predecessor outside the loop, so there is nowhere
    // to evaluate an address at the loop's entry value.
    if loop_info.header_idx == 0 {
        return 0;
    }

    let loop_defined = collect_loop_defined_classes(func, egraph, &loop_info.body);
    let mut invariant_cache: HashMap<ClassId, bool> = HashMap::new();

    let ivs = induction_vars(func, egraph, loop_info);
    if ivs.is_empty() {
        return 0;
    }

    let param_steps: BTreeMap<ClassId, i64> = ivs.iter().map(|iv| (iv.class, iv.step)).collect();
    let candidates = affine_addresses(
        func,
        egraph,
        loop_info,
        &ivs,
        &param_steps,
        &loop_defined,
        &mut invariant_cache,
    );
    if candidates.is_empty() {
        return 0;
    }

    // A pointer is live across the whole body, exactly as the induction variable
    // it steps beside is. The budget is the same one LICM hoists under: what the
    // body does not already need.
    let (gpr_demand, _) = super::pressure::concurrent_demand(
        func,
        egraph,
        loop_info.body.iter().copied(),
        &func.blocks[loop_info.header_idx].param_types,
    );
    let (gpr_budget, _) = super::pressure::budgets();
    let room = gpr_budget.saturating_sub(gpr_demand) as usize;
    if trace {
        eprintln!(
            "[lsr]   loop header={} candidates={} demand={gpr_demand} room={room}",
            loop_info.header_idx,
            candidates.len()
        );
    }
    if room == 0 {
        return 0;
    }
    let mut room = room;

    let edges = match header_edges(func, egraph, loop_info) {
        Some(edges) => edges,
        None => return 0,
    };

    let mut reduced = 0usize;
    let mut pointers: Vec<Pointer> = Vec::new();
    for group in group_by_base(egraph, &candidates) {
        if room == 0 {
            break;
        }
        let (addr, step) = (group.base, group.step);
        let saved = recomputed_classes(
            egraph,
            addr,
            &param_steps,
            &loop_defined,
            &mut invariant_cache,
        );
        let Some(entry) = entry_values(func, egraph, loop_info, &edges) else {
            if trace {
                eprintln!("[lsr]     {addr:?} skipped: the preheader does not jump to the header");
            }
            continue;
        };
        let Some(entry_value) =
            rebuild_at_entry(egraph, addr, &entry, &loop_defined, &mut HashMap::new())
        else {
            if trace {
                eprintln!("[lsr]     {addr:?} skipped: not computable on entry to the loop");
            }
            continue;
        };

        let header_id = func.blocks[loop_info.header_idx].id;
        let param_idx = func.blocks[loop_info.header_idx].param_types.len() as u32;
        func.blocks[loop_info.header_idx]
            .param_types
            .push(Type::I64);
        let pointer = egraph.add(ENode {
            op: Op::Pure(PureOp::BlockParam(header_id, param_idx, Type::I64)),
            children: smallvec![],
        });

        let stepped = egraph.add(ENode {
            op: Op::Pure(PureOp::Iconst(step, Type::I64)),
            children: smallvec![],
        });
        let next = egraph.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![pointer, stepped],
        });

        push_header_arg(func, edges.preheader_idx, header_id, entry_value);
        for &latch_idx in &edges.latch_indices {
            push_header_arg(func, latch_idx, header_id, next);
        }

        // Each address of the group is the pointer plus its constant offset,
        // which instruction selection folds into the access's addressing mode.
        let uses: BTreeMap<ClassId, ClassId> = group
            .members
            .iter()
            .map(|&(member, offset)| {
                let at = if offset == 0 {
                    pointer
                } else {
                    let k = egraph.add(ENode {
                        op: Op::Pure(PureOp::Iconst(offset, Type::I64)),
                        children: smallvec![],
                    });
                    egraph.add(ENode {
                        op: Op::Pure(PureOp::Add),
                        children: smallvec![pointer, k],
                    })
                };
                (member, at)
            })
            .collect();
        for &block_idx in &loop_info.body {
            for op in &mut func.blocks[block_idx].ops {
                let operand = match op {
                    EffectfulOp::Load { addr: a, .. } | EffectfulOp::Store { addr: a, .. } => a,
                    _ => continue,
                };
                if let EffOperand::Class(c) = *operand
                    && let Some(&at) = uses.get(&egraph.unionfind.find_immutable(c))
                {
                    *operand = EffOperand::Class(at);
                }
            }
        }

        if trace {
            eprintln!(
                "[lsr]     {addr:?} -> param {param_idx} stepping by {step}, saves {saved}, \
                 serves {} address(es)",
                group.members.len()
            );
        }
        room = room.saturating_sub(1);
        reduced += 1;
        pointers.push(Pointer {
            class: pointer,
            addr,
            step,
        });
    }

    if let Some(pointer) = pointers.first() {
        let replaced = replace_exit_test(
            func,
            egraph,
            loop_info,
            &edges,
            &ivs,
            &loop_defined,
            pointer,
            extra_roots,
        );
        if trace {
            match replaced {
                Ok(()) => eprintln!(
                    "[lsr]     exit test moved onto {:?}; the index is gone",
                    pointer.class
                ),
                Err(why) => eprintln!("[lsr]     exit test kept: {why}"),
            }
        }
    }

    reduced
}

/// Addresses that step alike and differ by a constant, reduced to one pointer.
struct Group {
    /// The address with its constant offset taken off, which the pointer
    /// carries.
    base: ClassId,
    step: i64,
    /// Every address the pointer serves, with its offset from `base`.
    members: Vec<(ClassId, i64)>,
}

/// The candidates grouped by the address they are a constant away from, in
/// the order their first member appears.
///
/// `recs[i].a`, `.b`, `.c` and `.total` are one address plus 0, 4, 8 and 12.
/// A pointer for each is four registers for what one pointer and four
/// displacements encode: `[p]`, `[p+4]`, `[p+8]`, `[p+12]`. Reduced one by one
/// they took `struct_fields`' update loop from 4 spill instructions to 6.
fn group_by_base(egraph: &EGraph, candidates: &[(ClassId, i64)]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for &(addr, step) in candidates {
        let (base, offset) = constant_offset(egraph, addr);
        match groups.iter_mut().find(|g| g.base == base && g.step == step) {
            Some(group) => group.members.push((addr, offset)),
            None => groups.push(Group {
                base,
                step,
                members: vec![(addr, offset)],
            }),
        }
    }
    groups
}

/// `c` as `base + offset`, peeling every `add` of a constant off the top.
fn constant_offset(egraph: &EGraph, c: ClassId) -> (ClassId, i64) {
    let mut base = egraph.unionfind.find_immutable(c);
    let mut offset = 0i64;
    while let Some(node) = single_node(egraph, base)
        && matches!(node.op, Op::Pure(PureOp::Add))
        && let [x, y] = node.children.as_slice()
    {
        let constant = |k: ClassId| match single_node(egraph, k).map(|n| &n.op) {
            Some(Op::Pure(PureOp::Iconst(v, _))) => Some(*v),
            _ => None,
        };
        let (rest, k) = match (constant(*x), constant(*y)) {
            (_, Some(k)) => (*x, k),
            (Some(k), None) => (*y, k),
            (None, None) => break,
        };
        let Some(sum) = offset.checked_add(k) else {
            break;
        };
        offset = sum;
        base = egraph.unionfind.find_immutable(rest);
    }
    (base, offset)
}

/// A header parameter this pass made: the address `addr` recomputed each
/// iteration, carried instead as `class` and advanced by `step` bytes.
struct Pointer {
    class: ClassId,
    addr: ClassId,
    step: i64,
}

/// Linear function test replacement: test `pointer` against its value at the
/// loop's bound instead of testing the induction variable, and remove the
/// induction variable when that was all it was carried for.
///
/// A loop whose index only feeds addresses carries it for the exit test alone
/// once those addresses are pointers: `inc ecx; cmp ecx, 0x20` beside two
/// stepped pointers in `transpose`. The pointer is `addr(i)`, an affine
/// function of the index with a non-zero coefficient, so `cc(i, bound)` holds
/// exactly when the matching unsigned order holds of `addr(i)` and
/// `addr(bound)` -- reversed when the coefficient is negative. That rests on
/// the same assumption the reduction does (see the module's sign-extension
/// note): no address between the two wraps, which a program can only tell
/// apart from the recomputation by addressing outside its objects.
///
/// Refused, with the reason, when the test is not `icmp` of the index against
/// a loop-invariant bound, when another counter steps in the loop (the pointer
/// would then not be a function of this index alone), or when anything but the
/// test and the index's own increment reads the index: then it is still
/// carried, and moving the test only adds a register for the limit.
#[allow(clippy::too_many_arguments)] // One loop's facts, each computed once by the caller.
fn replace_exit_test(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    edges: &HeaderEdges,
    ivs: &[InductionVar],
    loop_defined: &BTreeSet<ClassId>,
    pointer: &Pointer,
    extra_roots: &mut ExtraRoots,
) -> Result<(), &'static str> {
    let header_idx = loop_info.header_idx;
    let header_id = func.blocks[header_idx].id;

    let Some(EffectfulOp::Branch { cond, cc, .. }) = func.blocks[header_idx].ops.last() else {
        return Err("the header does not end in a branch");
    };
    let (cond, branch_cc) = (cond.class(), *cc);
    let Some(test) = single_node(egraph, cond) else {
        return Err("the condition is not one comparison");
    };
    let (Op::Pure(PureOp::Icmp(_)), [a, b]) = (&test.op, test.children.as_slice()) else {
        return Err("the condition is not an icmp");
    };
    let (a, b) = (
        egraph.unionfind.find_immutable(*a),
        egraph.unionfind.find_immutable(*b),
    );

    let stepping: Vec<&InductionVar> = ivs.iter().filter(|iv| iv.step != 0).collect();
    let [iv] = stepping.as_slice() else {
        return Err("not exactly one counter steps in the loop");
    };
    // The branch's code orders the comparison's operands as written.
    let (bound, index_cc) = if a == iv.class {
        (b, branch_cc)
    } else if b == iv.class {
        (a, branch_cc.swapped().ok_or("a parity or float condition")?)
    } else {
        return Err("the condition does not compare the counter");
    };
    // The index's signed order is the pointer's unsigned one, reversed when the
    // pointer runs against the index (its step and the index's differ in sign).
    let order = match index_cc {
        CondCode::Eq | CondCode::Ne => index_cc,
        CondCode::Slt => CondCode::Ult,
        CondCode::Sle => CondCode::Ule,
        CondCode::Sgt => CondCode::Ugt,
        CondCode::Sge => CondCode::Uge,
        _ => return Err("an unsigned or float comparison of the counter"),
    };
    let pointer_cc = if (pointer.step > 0) == (iv.step > 0) {
        order
    } else {
        order.swapped().expect("an integer order")
    };

    if index_is_read_elsewhere(func, egraph, edges, header_idx, iv, extra_roots) {
        return Err("the counter is read by more than its test and its increment");
    }

    // The limit: the address at the bound, computed where the loop is entered.
    let mut entry = entry_values(func, egraph, loop_info, edges)
        .ok_or("the preheader does not jump to the header")?;
    let bound_on_entry = rebuild_at_entry(egraph, bound, &entry, loop_defined, &mut HashMap::new())
        .ok_or("the bound is not computable on entry")?;
    entry.insert(iv.class, bound_on_entry);
    let limit = rebuild_at_entry(
        egraph,
        pointer.addr,
        &entry,
        loop_defined,
        &mut HashMap::new(),
    )
    .ok_or("the address at the bound is not computable on entry")?;

    let new_test = egraph.add(ENode {
        op: Op::Pure(PureOp::Icmp(pointer_cc)),
        children: smallvec![pointer.class, limit],
    });
    if let Some(EffectfulOp::Branch { cond, cc, .. }) = func.blocks[header_idx].ops.last_mut() {
        *cond = EffOperand::Class(new_test);
        *cc = pointer_cc;
    }
    extra_roots
        .entry(edges.preheader_idx)
        .or_default()
        .push(limit);

    // Nothing reads the counter now: drop it from the header and every edge in.
    let removed = iv.param_idx as u32;
    let kept: Vec<u32> = (0..func.blocks[header_idx].param_types.len() as u32)
        .filter(|&p| p != removed)
        .collect();
    egraph.rewrite_block_params(&BTreeMap::from([(header_id, kept)]));
    func.blocks[header_idx].param_types.remove(iv.param_idx);
    for &pred in std::iter::once(&edges.preheader_idx).chain(&edges.latch_indices) {
        if let Some(term) = func.blocks[pred].ops.last_mut() {
            for (target, args) in terminator_edges_mut(term) {
                if target == header_id {
                    args.expect_classes_mut().remove(iv.param_idx);
                }
            }
        }
    }
    Ok(())
}

/// Whether anything but `header_idx`'s branch condition and the back edges'
/// own argument for it reads the counter `iv`, directly or through anything
/// computed from it.
fn index_is_read_elsewhere(
    func: &Function,
    egraph: &EGraph,
    edges: &HeaderEdges,
    header_idx: usize,
    iv: &InductionVar,
    extra_roots: &ExtraRoots,
) -> bool {
    let header_id = func.blocks[header_idx].id;
    let mut roots: Vec<ClassId> = extra_roots.values().flatten().copied().collect();
    for (idx, block) in func.blocks.iter().enumerate() {
        for op in &block.ops {
            let edge_args = |target: BlockId, args: &TermArgs, roots: &mut Vec<ClassId>| {
                let into_header = target == header_id && edges.latch_indices.contains(&idx);
                roots.extend(
                    args.class_ids()
                        .enumerate()
                        .filter(|&(pos, _)| !(into_header && pos == iv.param_idx))
                        .map(|(_, c)| c),
                );
            };
            match op {
                EffectfulOp::Branch {
                    cond,
                    bb_true,
                    bb_false,
                    true_args,
                    false_args,
                    ..
                } => {
                    if idx != header_idx {
                        roots.push(cond.class());
                    }
                    edge_args(*bb_true, true_args, &mut roots);
                    edge_args(*bb_false, false_args, &mut roots);
                }
                EffectfulOp::Jump { target, args } => edge_args(*target, args, &mut roots),
                other => other.for_each_class_id(|c| roots.push(c)),
            }
        }
    }

    let target = egraph.unionfind.find_immutable(iv.class);
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    while let Some(c) = roots.pop() {
        let c = egraph.unionfind.find_immutable(c);
        if c == target {
            return true;
        }
        if c == ClassId::NONE || !seen.insert(c) {
            continue;
        }
        for node in &egraph.class(c).nodes {
            roots.extend(
                node.children
                    .iter()
                    .copied()
                    .filter(|&k| k != ClassId::NONE),
            );
        }
    }
    false
}

/// Append `arg` to whichever of `pred`'s successor argument lists targets
/// `header_id`.
fn push_header_arg(func: &mut Function, pred_idx: usize, header_id: BlockId, arg: ClassId) {
    let Some(term) = func.blocks[pred_idx].ops.last_mut() else {
        return;
    };
    match term {
        EffectfulOp::Jump { target, args } if *target == header_id => {
            args.expect_classes_mut().push(arg);
        }
        EffectfulOp::Branch {
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => {
            if *bb_true == header_id {
                true_args.expect_classes_mut().push(arg);
            }
            if *bb_false == header_id {
                false_args.expect_classes_mut().push(arg);
            }
        }
        _ => {}
    }
}

/// The addresses of loads and stores in the loop body that advance by a
/// constant, largest step first so the widest stride is reduced when the budget
/// is short.
///
/// Returns each address with its per-iteration step in bytes.
fn affine_addresses(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    ivs: &[InductionVar],
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
) -> Vec<(ClassId, i64)> {
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    let mut out: Vec<(ClassId, i64)> = Vec::new();

    for &block_idx in &loop_info.body {
        for op in &func.blocks[block_idx].ops {
            let addr = match op {
                EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } => addr.class(),
                _ => continue,
            };
            let addr = egraph.unionfind.find_immutable(addr);
            if !seen.insert(addr) {
                continue;
            }
            // An address x86-64 already encodes costs nothing to recompute, so
            // reducing it trades a free expression for a live register.
            if is_addressing_mode(
                egraph,
                addr,
                ivs,
                param_steps,
                loop_defined,
                invariant_cache,
            ) {
                continue;
            }
            for iv in ivs {
                if iv.step == 0 {
                    continue;
                }
                let mut step_cache: HashMap<ClassId, Option<i64>> = HashMap::new();
                let step = affine_step(
                    egraph,
                    addr,
                    iv,
                    param_steps,
                    loop_defined,
                    invariant_cache,
                    &mut step_cache,
                    0,
                );
                if let Some(step) = step
                    && step != 0
                {
                    out.push((addr, step));
                    break;
                }
            }
        }
    }

    out.sort_by_key(|&(cid, step)| (std::cmp::Reverse(step.abs()), cid.0));
    out
}

/// How many classes the loop body recomputes to build `c`, not counting the
/// induction variable it is built from.
///
/// This is what the reduction removes, and it is the count that says whether a
/// pointer is worth a register on a loop that has none spare.
fn recomputed_classes(
    egraph: &EGraph,
    c: ClassId,
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
) -> usize {
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    let mut stack = vec![c];
    while let Some(cid) = stack.pop() {
        let cid = egraph.unionfind.find_immutable(cid);
        if cid == ClassId::NONE || !seen.insert(cid) {
            continue;
        }
        if is_invariant(egraph, cid, param_steps, loop_defined, invariant_cache) {
            seen.remove(&cid);
            continue;
        }
        let Some(node) = single_node(egraph, cid) else {
            continue;
        };
        // A block parameter is the recurrence itself, not something rebuilt
        // from it.
        if matches!(node.op, Op::Pure(PureOp::BlockParam(..))) {
            seen.remove(&cid);
            continue;
        }
        stack.extend(node.children.iter().copied());
    }
    seen.len()
}

/// Whether `c` is `base + iv * scale`, which one `[base + index*scale]` encodes.
///
/// **This is what makes strength reduction on x86-64 a much narrower win than
/// the textbook describes.** A scaled index is part of every load and store's
/// encoding, so a subscript whose index is the induction variable itself costs
/// one sign extension and nothing else, and a pointer that replaces it costs a
/// register for the whole loop. What is left to win is the subscript the
/// addressing mode cannot hold: `a[i*n + k]`, where the multiply, the add and
/// the sign extension are all real instructions.
fn is_addressing_mode(
    egraph: &EGraph,
    c: ClassId,
    ivs: &[InductionVar],
    param_steps: &BTreeMap<ClassId, i64>,
    loop_defined: &BTreeSet<ClassId>,
    invariant_cache: &mut HashMap<ClassId, bool>,
) -> bool {
    let Some(node) = single_node(egraph, c) else {
        return false;
    };
    if !matches!(node.op, Op::Pure(PureOp::Add)) {
        return false;
    }
    let (a, b) = (
        egraph.unionfind.find_immutable(node.children[0]),
        egraph.unionfind.find_immutable(node.children[1]),
    );
    let index = if is_invariant(egraph, a, param_steps, loop_defined, invariant_cache) {
        b
    } else if is_invariant(egraph, b, param_steps, loop_defined, invariant_cache) {
        a
    } else {
        return false;
    };

    // Peel the scale, which the encoding holds, then the sign extension, which
    // is the one instruction this shape costs.
    let mut index = index;
    if let Some(node) = single_node(egraph, index) {
        let scaled = match node.op {
            Op::Pure(PureOp::Mul) => {
                let k = egraph
                    .get_constant(node.children[0])
                    .or_else(|| egraph.get_constant(node.children[1]));
                k.filter(|&(k, _)| matches!(k, 1 | 2 | 4 | 8)).map(|_| {
                    if egraph.get_constant(node.children[0]).is_some() {
                        node.children[1]
                    } else {
                        node.children[0]
                    }
                })
            }
            Op::Pure(PureOp::Shl) => egraph
                .get_constant(node.children[1])
                .filter(|&(n, _)| (0..=3).contains(&n))
                .map(|_| node.children[0]),
            _ => None,
        };
        if let Some(inner) = scaled {
            index = egraph.unionfind.find_immutable(inner);
        }
    }
    if let Some(node) = single_node(egraph, index)
        && matches!(node.op, Op::Pure(PureOp::Sext(_)))
    {
        index = egraph.unionfind.find_immutable(node.children[0]);
    }

    ivs.iter().any(|iv| iv.step != 0 && iv.class == index)
}
