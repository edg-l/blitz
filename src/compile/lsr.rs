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
//! induction variable with step `c`. An address is *affine* in it when it is
//! linear in the counter over loop-invariant leaves -- [`loop_linear_form`],
//! the analysis every loop pass shares -- so its per-iteration change is the
//! counter's coefficient times the step. The step may also be a value
//! the loop does not change (`b[k*n + j]` advances by `n*4`, [`step::step_of`]): it
//! takes a second register, for the increment, and saves a multiply.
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
//! # A multiple that is not an address
//!
//! `i * 7` read as a value is carried the same way, as a running sum
//! ([`reduce_multiples`]), in innermost loops and only where the multiply takes
//! more than one instruction.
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
//!
//! A runtime step can be anything, so `k*n` can wrap and land back inside the object
//! some rounds later. There the access has to run every round
//! ([`runs_every_round`]): two neighbouring rounds then both address the object, and
//! indices less than `2^31` apart differ by exactly the sign-extended 32-bit step. No
//! object is taken to be larger than that.

mod step;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use self::step::{Invariants, Step, step_of};
use super::cfg::{DomOrder, compute_idom, compute_rpo, keep_block_params, predecessor_indices};
use super::ifconv::reachable;
use super::indvar::{
    HeaderEdges, InductionVar, Linear, entry_values, header_edges, induction_vars, is_invariant,
    largest_value, linear_form, loop_linear_form, push_header_arg, rebuild_at_entry, single_node,
};
use super::licm::{ExtraRoots, LoopInfo, collect_loop_defined_classes, detect_loops};

/// Run loop strength reduction over every natural loop, innermost first.
///
/// A loop whose exit test is moved onto a pointer needs the pointer's limit
/// computed once, in the preheader; it is added to `extra_roots` there, which
/// is how LICM places what it hoists.
pub(super) fn run_lsr(func: &mut Function, egraph: &mut EGraph, extra_roots: &mut ExtraRoots) {
    let loops = detect_loops(func);
    if loops.is_empty() {
        return;
    }

    let trace = crate::trace::enabled_for("lsr", &func.name);
    let headers: BTreeSet<usize> = loops.iter().map(|l| l.header_idx).collect();
    // The pass adds parameters and no blocks, so one order serves every loop.
    let order = DomOrder::new(&compute_idom(func, &compute_rpo(func)));
    let mut reduced = 0usize;

    // Innermost first: `detect_loops` orders headers by RPO position, so a
    // nested loop's header follows the one that contains it.
    for loop_info in loops.iter().rev() {
        reduced += reduce_loop(
            func,
            egraph,
            loop_info,
            &headers,
            &order,
            extra_roots,
            trace,
        );
    }
    egraph.rebuild();

    if trace {
        eprintln!("[lsr] fn={}: {reduced} value(s) reduced", func.name);
    }
}

/// Reduce one loop, returning how many addresses and multiples it now carries.
/// `headers` holds the block index of every loop's header.
fn reduce_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    headers: &BTreeSet<usize>,
    order: &DomOrder,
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
    let mut invariants = Invariants {
        param_steps: &param_steps,
        loop_defined: &loop_defined,
        cache: &mut invariant_cache,
    };
    let candidates = affine_addresses(func, egraph, loop_info, &ivs, order, &mut invariants);
    let innermost = loop_info
        .body
        .iter()
        .all(|b| *b == loop_info.header_idx || !headers.contains(b));
    let has_multiples =
        innermost && !costly_multiples(func, egraph, loop_info, &ivs, &mut invariants).is_empty();
    if candidates.is_empty() && !has_multiples {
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
    for group in group_by_base(&candidates) {
        if room < registers_for(group.step) {
            continue;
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

        let Some(per_round) = step_at_entry(
            egraph,
            step,
            &Type::I64,
            &entry,
            &loop_defined,
            extra_roots.entry(edges.preheader_idx).or_default(),
        ) else {
            continue;
        };
        let (pointer, param_idx) = step_pointer(
            func,
            egraph,
            loop_info,
            &edges,
            &group,
            entry_value,
            per_round,
        );
        if trace {
            eprintln!(
                "[lsr]     {addr:?} -> param {param_idx} stepping by {step:?}, saves {saved}, \
                 serves {} address(es)",
                group.members.len()
            );
        }
        room -= registers_for(step);
        reduced += 1;
        match step {
            Step::Const(step) => {
                crate::trace::fired("lsr-pointer");
                pointers.push(Pointer {
                    class: pointer,
                    addr,
                    step,
                });
            }
            Step::Value(_) => crate::trace::fired("lsr-pointer-runtime-step"),
        }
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
        report_exit_test(replaced, pointer, trace);
    }

    if has_multiples {
        reduced += reduce_multiples(
            func,
            egraph,
            loop_info,
            &edges,
            &loop_defined,
            room,
            extra_roots,
            trace,
        );
    }
    reduced
}

/// Records what became of the loop's exit test, and prints it under `trace`.
fn report_exit_test(replaced: Result<(), &'static str>, pointer: &Pointer, trace: bool) {
    match replaced {
        Ok(()) => crate::trace::fired("lsr-exit-test"),
        Err(TOO_FAR) => crate::trace::fired("lsr-wrap-refused"),
        Err(_) => {}
    }
    if !trace {
        return;
    }
    match replaced {
        Ok(()) => eprintln!(
            "[lsr]     exit test moved onto {:?}; the index is gone",
            pointer.class
        ),
        Err(why) => eprintln!("[lsr]     exit test kept: {why}"),
    }
}

/// Registers a carried value stepping by `step` holds across the body: itself, and
/// a step no immediate can encode.
fn registers_for(step: Step) -> usize {
    match step {
        Step::Const(_) => 1,
        Step::Value(_) => 2,
    }
}

/// `step` as a class the loop can add each round. A runtime one is computed where
/// the loop is entered, by way of `hoisted`.
fn step_at_entry(
    egraph: &mut EGraph,
    step: Step,
    ty: &Type,
    entry: &BTreeMap<ClassId, ClassId>,
    loop_defined: &BTreeSet<ClassId>,
    hoisted: &mut Vec<ClassId>,
) -> Option<ClassId> {
    let class = step.class(egraph, ty);
    if matches!(step, Step::Const(_)) {
        return Some(class);
    }
    let class = rebuild_at_entry(egraph, class, entry, loop_defined, &mut HashMap::new())?;
    // The `lea` that steps the value scales the index it reads.
    hoisted.push(without_scale(egraph, class));
    Some(class)
}

/// Adds a header parameter that enters as `entry_value` and advances by
/// `per_round`, and makes each address of the group an offset from it. Returns
/// the parameter and its index.
fn step_pointer(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    edges: &HeaderEdges,
    group: &Group,
    entry_value: ClassId,
    per_round: ClassId,
) -> (ClassId, u32) {
    let header_id = func.blocks[loop_info.header_idx].id;
    let param_idx = func.blocks[loop_info.header_idx].param_types.len() as u32;
    func.blocks[loop_info.header_idx]
        .param_types
        .push(Type::I64);
    let pointer = egraph.add_op(PureOp::BlockParam(header_id, param_idx, Type::I64), &[]);

    let next = egraph.add_op(PureOp::Add, &[pointer, per_round]);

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
                let k = egraph.add_op(PureOp::Iconst(offset, Type::I64), &[]);
                egraph.add_op(PureOp::Add, &[pointer, k])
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
    (pointer, param_idx)
}

/// Carry each `iv * k` the body reads, `k` a constant or any value the loop does not
/// change, as a header parameter stepping by `step * k`, as many as `room` registers hold.
/// Returns how many it carried.
///
/// The parameter joins the multiple's e-class instead of replacing its uses:
/// both are functions of the header's parameters, equal on entry and equal
/// after every back edge, so they are equal wherever the counter is defined.
/// That is exact in wrapping arithmetic, unlike a step taken through a sign
/// extension, so a multiple that feeds no address may be reduced too.
#[allow(clippy::too_many_arguments)] // One loop's facts, each computed once by the caller.
fn reduce_multiples(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    edges: &HeaderEdges,
    loop_defined: &BTreeSet<ClassId>,
    mut room: usize,
    extra_roots: &mut ExtraRoots,
    trace: bool,
) -> usize {
    let header_idx = loop_info.header_idx;
    let header_id = func.blocks[header_idx].id;
    // Read again after the address reduction: it can take the last use of a
    // multiple, and the exit test's replacement can remove a parameter.
    let ivs = induction_vars(func, egraph, loop_info);
    let param_steps: BTreeMap<ClassId, i64> = ivs.iter().map(|iv| (iv.class, iv.step)).collect();
    let mut invariants = Invariants {
        param_steps: &param_steps,
        loop_defined,
        cache: &mut HashMap::new(),
    };
    let multiples = costly_multiples(func, egraph, loop_info, &ivs, &mut invariants);

    let mut carried = 0;
    for (multiple, iv) in multiples {
        let Some(step) = step_of(egraph, multiple, iv, &mut invariants) else {
            continue;
        };
        if room < registers_for(step) {
            continue;
        }
        let Some(entry) = entry_values(func, egraph, loop_info, edges) else {
            continue;
        };
        let Some(entry_value) =
            rebuild_at_entry(egraph, multiple, &entry, loop_defined, &mut HashMap::new())
        else {
            continue;
        };
        let ty = egraph.class(multiple).ty.clone();
        let Some(per_round) = step_at_entry(
            egraph,
            step,
            &ty,
            &entry,
            loop_defined,
            extra_roots.entry(edges.preheader_idx).or_default(),
        ) else {
            continue;
        };
        room -= registers_for(step);
        let param_idx = func.blocks[header_idx].param_types.len() as u32;
        func.blocks[header_idx].param_types.push(ty.clone());
        let sum = egraph.add_op(PureOp::BlockParam(header_id, param_idx, ty), &[]);
        let next = egraph.add_op(PureOp::Add, &[sum, per_round]);
        push_header_arg(func, edges.preheader_idx, header_id, entry_value);
        for &latch_idx in &edges.latch_indices {
            push_header_arg(func, latch_idx, header_id, next);
        }
        egraph.merge(sum, multiple);
        carried += 1;
        crate::trace::fired("lsr-running-sum");
        if trace {
            eprintln!("[lsr]     {multiple:?} -> param {param_idx}, a running sum of {step:?}");
        }
    }
    carried
}

/// Every `iv * k` the loop body reads that costs more than an `add`, with the
/// counter it multiplies.
fn costly_multiples<'a>(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    ivs: &'a [InductionVar],
    invariants: &mut Invariants,
) -> Vec<(ClassId, &'a InductionVar)> {
    let mut roots = Vec::new();
    for &block_idx in &loop_info.body {
        for op in &func.blocks[block_idx].ops {
            op.for_each_class_id(|c| roots.push(c));
        }
    }
    let mut multiples = Vec::new();
    for c in reachable(egraph, &roots) {
        let counter = ivs.iter().filter(|iv| iv.step != 0).find(|iv| {
            multiplier_of(egraph, c, iv.class).is_some_and(|k| match egraph.get_constant(k) {
                Some((k, _)) => is_costly_multiplier(k),
                None => invariants.holds(egraph, k),
            })
        });
        multiples.extend(counter.map(|iv| (c, iv)));
    }
    multiples
}

/// The other factor when `c` is a product of `counter`.
fn multiplier_of(egraph: &EGraph, c: ClassId, counter: ClassId) -> Option<ClassId> {
    let node = single_node(egraph, c)?;
    let (Op::Pure(PureOp::Mul), [a, b]) = (&node.op, node.children.as_slice()) else {
        return None;
    };
    if egraph.unionfind.find_immutable(*a) == counter {
        Some(*b)
    } else if egraph.unionfind.find_immutable(*b) == counter {
        Some(*a)
    } else {
        None
    }
}

/// Whether multiplying by `k` takes more than the one `add` a running sum
/// does: a power of two is one shift, and 3, 5 and 9 are one `lea`.
fn is_costly_multiplier(k: i64) -> bool {
    k != 0 && !k.unsigned_abs().is_power_of_two() && !matches!(k, 3 | 5 | 9)
}

/// Addresses that step alike and differ by a constant, reduced to one pointer.
struct Group {
    /// The address the pointer carries: the group's first member.
    base: ClassId,
    step: Step,
    /// Every address the pointer serves, with its offset from `base`.
    members: Vec<(ClassId, i64)>,
}

/// The candidates grouped by the address they are a constant away from, in
/// the order their first member appears.
///
/// `recs[i].a`, `.b`, `.c` and `.total` are one address plus 0, 4, 8 and 12:
/// linear forms with the same terms and different constants. A pointer for
/// each is four registers for what one pointer and four displacements encode,
/// `[p]` to `[p+12]`; reduced one by one they took `struct_fields`' update
/// loop from 4 spill instructions to 6.
fn group_by_base(candidates: &[Candidate]) -> Vec<Group> {
    let mut groups: Vec<(Group, &Linear)> = Vec::new();
    for c in candidates {
        match groups
            .iter_mut()
            .find(|(g, form)| g.step == c.step && form.terms == c.form.terms)
        {
            Some((group, form)) => {
                if let Some(offset) = c.form.constant.checked_sub(form.constant) {
                    group.members.push((c.addr, offset));
                }
            }
            None => groups.push((
                Group {
                    base: c.addr,
                    step: c.step,
                    members: vec![(c.addr, 0)],
                },
                &c.form,
            )),
        }
    }
    groups.into_iter().map(|(g, _)| g).collect()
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
/// `addr(bound)` -- reversed when the coefficient is negative -- as long as no
/// address between the two wraps. The loop addressing them all is no argument
/// for that: it may run no iteration, or leave early. [`safe_bound`] is where
/// it is made true.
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
    let init = *entry
        .get(&iv.class)
        .ok_or("the counter has no value on entry")?;
    let coefficient = pointer.step / iv.step;
    let bound_on_entry = safe_bound(
        func,
        egraph,
        loop_info,
        init,
        bound_on_entry,
        index_cc,
        coefficient,
    )?;
    entry.insert(iv.class, bound_on_entry);
    let limit = rebuild_at_entry(
        egraph,
        pointer.addr,
        &entry,
        loop_defined,
        &mut HashMap::new(),
    )
    .ok_or("the address at the bound is not computable on entry")?;

    let new_test = egraph.add_op(PureOp::Icmp(pointer_cc), &[pointer.class, limit]);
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
    keep_block_params(func, egraph, &BTreeMap::from([(header_id, kept)]));
    Ok(())
}

/// Why [`safe_bound`] refuses.
const TOO_FAR: &str = "the address at the bound may wrap";

/// `bound`, or a value the loop's test cannot tell from it, whose address is
/// ordered against `addr(init)` the way `bound` is against `init`.
///
/// A user address is below `2^47` and at least `2^16` (`mmap_min_addr`), so
/// from an address the program may use, up to `2^46` bytes upwards and `2^16`
/// downwards stay clear of both ends of the address space. Further down is safe
/// only when the pointer descends and nothing but the test ends the loop: the
/// loop then addresses everything down to its bound.
///
/// Constants are checked. A runtime bound has two ways out of that range. On
/// the wrong side of `init` the loop runs no iteration, and any other bound
/// that runs none does as well, so it is clamped to the nearest one. On the
/// right side it is as far as its type or its known range lets it be, and a
/// 64-bit bound with neither is refused: a search told to stop at `i64::MAX` is
/// a program that means it.
fn safe_bound(
    func: &Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    init: ClassId,
    bound: ClassId,
    index_cc: CondCode,
    coefficient: i64,
) -> Result<ClassId, &'static str> {
    const UP: i128 = 1 << 46;
    const DOWN: i128 = 1 << 16;

    let ends_only_at_the_test = loop_info
        .body
        .iter()
        .filter(|&&idx| idx != loop_info.header_idx)
        .all(|&idx| {
            func.blocks[idx].ops.last().is_some_and(|term| {
                let inside = |id: BlockId| loop_info.body.iter().any(|&i| func.blocks[i].id == id);
                match term {
                    EffectfulOp::Jump { target, .. } => inside(*target),
                    EffectfulOp::Branch {
                        bb_true, bb_false, ..
                    } => inside(*bb_true) && inside(*bb_false),
                    _ => false,
                }
            })
        });
    let reaches = |distance: i128| {
        let bytes = distance * i128::from(coefficient);
        (-DOWN < bytes && bytes < UP) || (-UP < bytes && bytes < 0 && ends_only_at_the_test)
    };

    let up = matches!(index_cc, CondCode::Slt | CondCode::Sle);
    let init_const = egraph.get_constant(init).map(|(k, _)| k);
    let bound_const = egraph.get_constant(bound).map(|(k, _)| k);
    let ty = egraph.class(bound).ty.clone();
    if matches!(index_cc, CondCode::Eq | CondCode::Ne) {
        // Wrapping keeps unequal addresses unequal until they are `2^64` bytes
        // apart.
        let farthest = match (init_const, bound_const) {
            (Some(from), Some(to)) => (i128::from(to) - i128::from(from)).abs(),
            _ => 1i128 << ty.bit_width(),
        };
        return if farthest * i128::from(coefficient).abs() < 1 << 64 {
            Ok(bound)
        } else {
            Err(TOO_FAR)
        };
    }
    if let (Some(from), Some(to)) = (init_const, bound_const) {
        let distance = i128::from(to) - i128::from(from);
        // The wrong side: no iteration runs, so nothing is addressed.
        let runs = if up { distance >= 0 } else { distance <= 0 };
        let bytes = distance * i128::from(coefficient);
        return if (runs && reaches(distance)) || bytes.abs() < DOWN {
            Ok(bound)
        } else {
            Err(TOO_FAR)
        };
    }

    // How far the bound can be from `init` on the side the loop runs towards.
    let preds = predecessor_indices(func);
    let largest = largest_value(func, egraph, &|| &preds[..], bound, &mut BTreeMap::new())
        .filter(|&most| most < 1 << (ty.bit_width() - 1));
    let span = 1i128 << ty.bit_width();
    let farthest = match (largest, init_const) {
        // Both ends known not to be negative.
        (Some(most), Some(0..)) if up => i128::from(most),
        _ => span,
    };
    if !reaches(if up { farthest } else { -farthest }) {
        return Err(TOO_FAR);
    }

    // The nearest bound that runs no iteration: `init` for a strict order, one
    // short of it for the others, which needs a constant to step back from.
    let min = -1i64 << (ty.bit_width() - 1);
    let nearest = match index_cc {
        CondCode::Slt | CondCode::Sgt => init,
        _ => {
            let from = init_const.ok_or("an inclusive bound with a runtime start")?;
            let (last, back) = if up { (min, -1) } else { (!min, 1) };
            if from == last {
                return Err(TOO_FAR);
            }
            egraph.add_op(PureOp::Iconst(from + back, ty), &[])
        }
    };
    // Already no lower than a start at zero or just before it.
    if up && largest.is_some() && egraph.get_constant(nearest).is_some_and(|(k, _)| k <= 0) {
        return Ok(bound);
    }
    crate::trace::fired("lsr-bound-clamped");
    let cc = if up { CondCode::Slt } else { CondCode::Sgt };
    let beyond = egraph.add_op(PureOp::Icmp(cc), &[bound, nearest]);
    Ok(egraph.add_op(PureOp::Select(cc), &[beyond, nearest, bound]))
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

/// The addresses of loads and stores in the loop body that advance by the same amount
/// every round. Runtime steps come first, since each saves a multiply, then the
/// largest constant, so the widest stride is reduced when the budget is short.
fn affine_addresses(
    func: &Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    ivs: &[InductionVar],
    order: &DomOrder,
    invariants: &mut Invariants,
) -> Vec<Candidate> {
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    let mut every_round: BTreeMap<ClassId, bool> = BTreeMap::new();
    let mut addresses: Vec<ClassId> = Vec::new();
    for &block_idx in &loop_info.body {
        for op in &func.blocks[block_idx].ops {
            let addr = match op {
                EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } => addr.class(),
                _ => continue,
            };
            let addr = egraph.unionfind.find_immutable(addr);
            if seen.insert(addr) {
                addresses.push(addr);
            }
            *every_round.entry(addr).or_default() |= runs_every_round(loop_info, order, block_idx);
        }
    }

    let mut out: Vec<Candidate> = Vec::new();
    for addr in addresses {
        // An address x86-64 already encodes costs nothing to recompute, so
        // reducing it trades a free expression for a live register.
        if is_addressing_mode(
            egraph,
            addr,
            ivs,
            invariants.param_steps,
            invariants.loop_defined,
            invariants.cache,
        ) {
            continue;
        }
        let stepping = || ivs.iter().filter(|iv| iv.step != 0);
        let candidate = stepping()
            .find_map(|iv| constant_step(egraph, addr, iv, invariants))
            .or_else(|| {
                if !every_round[&addr] {
                    return None;
                }
                stepping().find_map(|iv| runtime_step(egraph, addr, iv, invariants))
            });
        out.extend(candidate);
    }

    out.sort_by_key(|c| {
        let bytes = match c.step {
            Step::Const(k) => k.unsigned_abs(),
            Step::Value(_) => u64::MAX,
        };
        (std::cmp::Reverse(bytes), c.addr.0)
    });
    out
}

/// Whether every round that goes on to another one runs `block_idx`.
fn runs_every_round(loop_info: &LoopInfo, order: &DomOrder, block_idx: usize) -> bool {
    loop_info
        .latches
        .iter()
        .all(|&latch| order.dominates(block_idx, latch))
}

/// `addr` as linear in `iv` with a constant step.
fn constant_step(
    egraph: &EGraph,
    addr: ClassId,
    iv: &InductionVar,
    invariants: &mut Invariants,
) -> Option<Candidate> {
    let form = loop_linear_form(
        egraph,
        addr,
        iv,
        invariants.param_steps,
        invariants.loop_defined,
        invariants.cache,
    )?;
    let step = form.coefficient(iv.class).checked_mul(iv.step)?;
    (step != 0).then_some(Candidate {
        addr,
        step: Step::Const(step),
        form,
    })
}

/// `addr` advancing by a value the loop does not change. Its products of the counter
/// are terms of the form like any other, which is enough to group addresses a
/// constant apart.
fn runtime_step(
    egraph: &mut EGraph,
    addr: ClassId,
    iv: &InductionVar,
    invariants: &mut Invariants,
) -> Option<Candidate> {
    let step = step_of(egraph, addr, iv, invariants)?;
    if matches!(step, Step::Const(_)) {
        return None;
    }
    let form = linear_form(egraph, addr, &mut |leaf| Some(Linear::leaf(leaf)))?;
    Some(Candidate { addr, step, form })
}

/// An address the loop recomputes, how far it moves each iteration, and its
/// linear form in the counter.
struct Candidate {
    addr: ClassId,
    step: Step,
    form: Linear,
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
    let mut index = without_scale(egraph, index);
    if let Some(node) = single_node(egraph, index)
        && matches!(node.op, Op::Pure(PureOp::Sext(_)))
    {
        index = egraph.unionfind.find_immutable(node.children[0]);
    }

    ivs.iter().any(|iv| iv.step != 0 && iv.class == index)
}

/// `c` without the scale of 1, 2, 4 or 8 that an addressing mode applies itself.
fn without_scale(egraph: &EGraph, c: ClassId) -> ClassId {
    let c = egraph.unionfind.find_immutable(c);
    let Some(node) = single_node(egraph, c) else {
        return c;
    };
    let constant = |i: usize| egraph.get_constant(node.children[i]).map(|(k, _)| k);
    let is_scale = |k: Option<i64>| matches!(k, Some(1 | 2 | 4 | 8));
    let index = match node.op {
        Op::Pure(PureOp::Mul) if is_scale(constant(0)) => node.children[1],
        Op::Pure(PureOp::Mul) if is_scale(constant(1)) => node.children[0],
        Op::Pure(PureOp::Shl) if matches!(constant(1), Some(0..=3)) => node.children[0],
        _ => c,
    };
    egraph.unionfind.find_immutable(index)
}
