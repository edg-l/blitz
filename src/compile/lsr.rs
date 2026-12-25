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
//! ([`exit_test`]).
//!
//! Pointers that step alike and are any other distance apart share the step: the first is
//! carried, and each of the others is it plus the distance between the two on entry, which
//! an addressing mode adds. It takes the register the pointer would have and no instruction
//! a round. Such an address is based on the first pointer and may lie in another object, so
//! no pass after this one may ask which object an address is in.
//!
//! # An address the encoding holds
//!
//! `base + i * scale` is part of a load's encoding, so on its own it is left
//! alone. When such addresses are all that keep the counter alive, carrying them
//! too removes the counter's step and its sign extension from the loop.
//! [`retire_counter`] takes them where that is fewer instructions.
//!
//! # A counter that stays anyway
//!
//! `out[i + j]` in a loop over `j` is `out + i * 4`, fixed in the loop, plus `j * 4`. Where
//! something else keeps `j`, a pointer would be stepped beside it for nothing:
//! [`index_by_counter`] computes the fixed part on entry, and the addressing mode adds the
//! counter. It takes the register the pointer would have and no instruction a round.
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

mod exit_test;
mod step;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::ir::effectful::{EffOperand, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use self::exit_test::{ExitTest, TOO_FAR, index_is_read_elsewhere};
use self::step::{Invariants, Step, step_of};
use super::cfg::{BlockList, DomOrder, compute_idom, compute_rpo, predecessor_indices};
use super::ifconv::reachable;
use super::indvar::{
    HeaderEdges, InductionVar, Linear, bounded_induction_vars, entry_values, header_edges,
    increment_of, induction_vars, is_invariant, linear_form, loop_linear_form, push_header_arg,
    rebuild_at_entry, single_node,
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
    let idom = compute_idom(func, &compute_rpo(func));
    let shape = Shape {
        headers: loops.iter().map(|l| l.header_idx).collect(),
        order: DomOrder::new(&idom),
        preds: predecessor_indices(func),
    };
    let mut reduced = 0usize;
    let mut stepped = BTreeMap::new();

    // Innermost first: `detect_loops` orders headers by RPO position, so a
    // nested loop's header follows the one that contains it.
    for loop_info in loops.iter().rev() {
        let stepped = &mut stepped;
        reduced += reduce_loop(func, egraph, loop_info, &shape, extra_roots, stepped, trace);
    }
    start_from_pointers(func, egraph, &mut stepped, &idom, extra_roots);
    egraph.rebuild();
    for root in extra_roots.values_mut().flatten() {
        *root = egraph.find_immutable(*root);
    }

    if trace {
        eprintln!("[lsr] fn={}: {reduced} value(s) reduced", func.name);
    }
}

/// A loop whose addresses were made pointers.
struct Stepped {
    preheader_idx: usize,
    body: BTreeSet<usize>,
    loop_defined: BTreeSet<ClassId>,
    /// What the header holds: its parameters, each as itself, and every address a pointer
    /// has the value of, as that pointer.
    held: BTreeMap<ClassId, ClassId>,
}

/// Starts each loop that goes on where another stops from the pointers of that one.
///
/// The loops a vectorized one is split into hand the counter on, and each computed its
/// first addresses from it again. Only what the later loop is entered with is rewritten. As
/// an equality of the address and the pointer it would hold in the earlier loop too, and
/// extraction, which has one form for a value, would undo the pointers there.
fn start_from_pointers(
    func: &mut Function,
    egraph: &mut EGraph,
    stepped: &mut BTreeMap<usize, Stepped>,
    idom: &[Option<usize>],
    extra_roots: &mut ExtraRoots,
) {
    // In this order a loop is entered with what the one before it was made to hold.
    for header in compute_rpo(func) {
        let Some(next) = stepped.get(&header) else {
            continue;
        };
        let above = std::iter::successors(Some(next.preheader_idx), |&b| idom.get(b).copied()?);
        let Some(before) = above.filter_map(|b| stepped.get(&b)).next() else {
            continue;
        };
        if before.body.contains(&next.preheader_idx) || before.held.is_empty() {
            continue;
        }
        let mut memo = HashMap::new();
        let mut from_pointers = |egraph: &mut EGraph, c| {
            rebuild_at_entry(egraph, c, &before.held, &before.loop_defined, &mut memo)
        };
        // The distances between the addresses, which the loop reads as well.
        let mut distances = BTreeMap::new();
        for root in extra_roots.get(&next.preheader_idx).into_iter().flatten() {
            let root = egraph.find_immutable(*root);
            if let Some(same) = from_pointers(egraph, root)
                && same != root
            {
                distances.insert(root, same);
            }
        }
        if let Some(end) = func.blocks[next.preheader_idx].ops.last_mut() {
            end.for_each_class_id_mut(|c| {
                if let Some(same) = from_pointers(egraph, *c)
                    && same != egraph.find_immutable(*c)
                {
                    crate::trace::fired("lsr-from-pointer");
                    *c = same;
                }
            });
        }
        if distances.is_empty() {
            continue;
        }
        let all = read_instead(func, egraph, &next.body, &distances);
        let roots = extra_roots.entry(next.preheader_idx).or_default();
        if all {
            roots.retain(|&root| !distances.contains_key(&egraph.find_immutable(root)));
        }
        roots.extend(distances.values());
        let (nothing, mut memo) = (BTreeSet::new(), HashMap::new());
        let next = stepped.get_mut(&header).expect("found above");
        for pointer in next.held.values_mut() {
            let same = rebuild_at_entry(egraph, *pointer, &distances, &nothing, &mut memo);
            *pointer = same.unwrap_or(*pointer);
        }
    }
}

/// Makes the operations of `body` read `instead[c]` wherever they read `c`, however deep in
/// an expression. Returns whether every operation could be rewritten.
fn read_instead(
    func: &mut Function,
    egraph: &mut EGraph,
    body: &BTreeSet<usize>,
    instead: &BTreeMap<ClassId, ClassId>,
) -> bool {
    let mut all = true;
    // No value counts as the loop's own, so parameters and loads stay as they are.
    let (nothing, mut memo) = (BTreeSet::new(), HashMap::new());
    for &block in body {
        for op in &mut func.blocks[block].ops {
            op.for_each_class_id_mut(|c| {
                if *c == ClassId::NONE {
                    return;
                }
                match rebuild_at_entry(egraph, *c, instead, &nothing, &mut memo) {
                    Some(new) => *c = new,
                    None => all = false,
                }
            });
        }
    }
    all
}

/// How the function's blocks connect.
///
/// The pass adds parameters, and no blocks or edges, so this holds for every loop it reduces.
struct Shape {
    /// The block index of every loop's header.
    headers: BTreeSet<usize>,
    order: DomOrder,
    preds: Vec<BlockList>,
}

/// What the pass knows about one loop.
struct LoopFacts<'a> {
    info: &'a LoopInfo,
    shape: &'a Shape,
    edges: HeaderEdges,
    ivs: Vec<InductionVar>,
    /// The step of each counter in `ivs`.
    param_steps: BTreeMap<ClassId, i64>,
    loop_defined: BTreeSet<ClassId>,
}

/// Reduce one loop, returning how many addresses and multiples it now carries.
///
/// Adds it to `stepped`, by its header, for [`start_from_pointers`].
fn reduce_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    shape: &Shape,
    extra_roots: &mut ExtraRoots,
    stepped: &mut BTreeMap<usize, Stepped>,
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
    let addresses = affine_addresses(func, egraph, loop_info, &ivs, shape, &mut invariants);
    let innermost = loop_info
        .body
        .iter()
        .all(|b| *b == loop_info.header_idx || !shape.headers.contains(b));
    let has_multiples =
        innermost && !costly_multiples(func, egraph, loop_info, &ivs, &mut invariants).is_empty();
    if addresses.is_empty() && !has_multiples {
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
            addresses.iter().filter(|a| !a.encoded).count()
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

    let facts = LoopFacts {
        info: loop_info,
        shape,
        edges,
        ivs,
        param_steps,
        loop_defined,
    };
    let every_group = group_by_base(addresses.iter());
    let retired = retire_counter(func, egraph, &facts, &every_group, room, extra_roots);
    let groups = if retired.is_some() {
        every_group
    } else {
        let groups = group_by_base(addresses.iter().filter(|a| !a.encoded));
        match counter_that_stays(func, egraph, &facts, &groups, extra_roots) {
            Some(counter) => index_by_counter(
                func,
                egraph,
                &facts,
                counter,
                groups,
                &mut room,
                extra_roots,
                trace,
            ),
            None => groups,
        }
    };
    let carried = groups.len();
    let pointers = reduce_groups(func, egraph, &facts, groups, &mut room, extra_roots, trace);
    let mut reduced = pointers.len();
    let mut counter_stays = true;

    let constant = pointers.iter().find_map(|p| match p.step {
        Step::Const(step) => Some((p, step)),
        Step::Value(_) => None,
    });
    if let Some((pointer, step)) = constant {
        let test = match retired {
            Some(test) => {
                assert_eq!(
                    reduced, carried,
                    "a counter is retired with every group carried"
                );
                Ok(test)
            }
            None => exit_test::plan(
                func,
                egraph,
                &facts,
                (pointer.addr, step),
                &BTreeSet::new(),
                extra_roots,
            ),
        };
        report_exit_test(&test, pointer, trace);
        if let Ok(test) = test {
            counter_stays = false;
            test.apply(func, egraph, &facts, pointer.class, extra_roots);
        }
    }

    if has_multiples {
        reduced += reduce_multiples(func, egraph, &facts, room, extra_roots, trace);
    }
    let header = &func.blocks[loop_info.header_idx];
    let mut held = BTreeMap::new();
    // Nothing after the loop reads a counter that is gone.
    if counter_stays {
        for i in 0..header.param_types.len() {
            held.extend(
                egraph
                    .block_param_class(header.id, i as u32)
                    .map(|c| (c, c)),
            );
        }
        let constant = pointers.iter().filter(|p| matches!(p.step, Step::Const(_)));
        held.extend(constant.map(|p| (egraph.find_immutable(p.addr), p.class)));
    }
    stepped.insert(
        loop_info.header_idx,
        Stepped {
            preheader_idx: facts.edges.preheader_idx,
            body: loop_info.body.clone(),
            loop_defined: facts.loop_defined,
            held,
        },
    );
    reduced
}

/// The loop's one counter, if something still reads it with every group in `groups` a pointer,
/// and may index memory as it is: it is never negative, so its sign extension is free. With
/// it, the constant it starts at.
///
/// A start known at run time is refused. The anchor of [`index_by_counter`] would cost a
/// shift and a subtraction, and the loop after a vectorized one, which has such a start, may
/// run a single round.
fn counter_that_stays<'a>(
    func: &Function,
    egraph: &EGraph,
    facts: &'a LoopFacts,
    groups: &[Group],
    extra_roots: &ExtraRoots,
) -> Option<(&'a InductionVar, i64)> {
    let mut stepping = facts.ivs.iter().filter(|iv| iv.step != 0);
    let counter = stepping.next()?;
    if stepping.next().is_some() {
        return None;
    }
    if !groups.iter().any(|g| index_scale(g, counter).is_some()) {
        return None;
    }
    let entry = entry_values(func, egraph, facts.info, &facts.edges)?;
    let (start @ 0..=MAX_START, _) = egraph.get_constant(*entry.get(&counter.class)?)? else {
        return None;
    };
    if !bounded_induction_vars(func, egraph, facts.info, &|| &facts.shape.preds)
        .iter()
        .any(|&(class, _)| class == counter.class)
    {
        return None;
    }
    let carried = groups
        .iter()
        .flat_map(|g| g.members.iter().map(|&(member, _)| member))
        .collect();
    index_is_read_elsewhere(func, egraph, facts, counter, &carried, extra_roots)
        .then_some((counter, start))
}

/// What an addressing mode multiplies `counter` by to step as `group` does.
fn index_scale(group: &Group, counter: &InductionVar) -> Option<i64> {
    let Step::Const(step) = group.step else {
        return None;
    };
    let scale = step / counter.step;
    (step % counter.step == 0 && matches!(scale, 1 | 2 | 4 | 8)).then_some(scale)
}

/// The greatest start of a counter whose distance from 0 a displacement holds at any scale.
const MAX_START: i64 = i32::MAX as i64 / 8;

/// Rewrites each group an addressing mode can hold as `anchor + counter * scale`, with the
/// anchor computed where the loop is entered, and returns the other groups. An anchor takes
/// one register from `room`.
#[expect(
    clippy::too_many_arguments,
    reason = "the state every step of the pass changes"
)]
fn index_by_counter(
    func: &mut Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    (counter, start): (&InductionVar, i64),
    groups: Vec<Group>,
    room: &mut usize,
    extra_roots: &mut ExtraRoots,
    trace: bool,
) -> Vec<Group> {
    let Some(entry) = entry_values(func, egraph, facts.info, &facts.edges) else {
        return groups;
    };
    let mut others = Vec::new();
    for group in groups {
        let entry_value = rebuild_at_entry(
            egraph,
            group.base,
            &entry,
            &facts.loop_defined,
            &mut HashMap::new(),
        );
        let (Some(entry_value), Some(scale), 1..) =
            (entry_value, index_scale(&group, counter), *room)
        else {
            others.push(group);
            continue;
        };
        let anchor = if start == 0 {
            entry_value
        } else {
            let before = egraph.add_op(PureOp::Iconst(-start * scale, Type::I64), &[]);
            egraph.add_op(PureOp::Add, &[entry_value, before])
        };
        let hoisted = extra_roots.entry(facts.edges.preheader_idx).or_default();
        hoisted.push(anchor);
        let index = scaled_index(egraph, counter.class, scale);
        let at = egraph.add_op(PureOp::Add, &[anchor, index]);
        address_from(func, egraph, facts, &group, at);
        *room -= 1;
        crate::trace::fired("lsr-counter-index");
        if trace {
            eprintln!(
                "[lsr]     {:?} -> {anchor:?} plus the counter times {scale}, serves {} address(es)",
                group.base,
                group.members.len()
            );
        }
    }
    others
}

/// `index`, 32 or 64 bits wide, sign-extended and times `scale`.
fn scaled_index(egraph: &mut EGraph, index: ClassId, scale: i64) -> ClassId {
    let index = if egraph.class(index).ty == Type::I64 {
        index
    } else {
        egraph.add_op(PureOp::Sext(Type::I64), &[index])
    };
    if scale == 1 {
        return index;
    }
    let scale = egraph.add_op(PureOp::Iconst(scale, Type::I64), &[]);
    egraph.add_op(PureOp::Mul, &[index, scale])
}

/// Makes a pointer of every group `room` registers allow, taking them from it.
fn reduce_groups(
    func: &mut Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    groups: Vec<Group>,
    room: &mut usize,
    extra_roots: &mut ExtraRoots,
    trace: bool,
) -> Vec<Pointer> {
    let mut pointers: Vec<Pointer> = Vec::new();
    for group in groups {
        let (addr, step) = (group.base, group.step);
        let beside = pointers.iter().find(|p| p.step == step);
        let beside = beside.map(|p| (p.class, p.entry_value));
        let registers = match beside {
            Some(_) => 1,
            None => registers_for(step),
        };
        if *room < registers {
            continue;
        }
        let Some(entry) = entry_values(func, egraph, facts.info, &facts.edges) else {
            if trace {
                eprintln!("[lsr]     {addr:?} skipped: the preheader does not jump to the header");
            }
            continue;
        };
        let Some(entry_value) = rebuild_at_entry(
            egraph,
            addr,
            &entry,
            &facts.loop_defined,
            &mut HashMap::new(),
        ) else {
            if trace {
                eprintln!("[lsr]     {addr:?} skipped: not computable on entry to the loop");
            }
            continue;
        };

        if let Some((pointer, start)) = beside {
            let distance = egraph.add_op(PureOp::Sub, &[entry_value, start]);
            let hoisted = extra_roots.entry(facts.edges.preheader_idx).or_default();
            hoisted.push(distance);
            let class = egraph.add_op(PureOp::Add, &[pointer, distance]);
            address_from(func, egraph, facts, &group, class);
            if trace {
                eprintln!(
                    "[lsr]     {addr:?} -> a fixed distance from {pointer:?}, serves {} address(es)",
                    group.members.len()
                );
            }
            *room -= registers;
            crate::trace::fired("lsr-shared-step");
            pointers.push(Pointer {
                class,
                addr,
                step,
                entry_value,
            });
            continue;
        }

        let Some(per_round) = step_at_entry(
            egraph,
            step,
            &Type::I64,
            &entry,
            &facts.loop_defined,
            extra_roots.entry(facts.edges.preheader_idx).or_default(),
        ) else {
            continue;
        };
        let saved = recomputed_classes(egraph, addr, facts);
        let (class, param_idx) = step_pointer(func, egraph, facts, entry_value, per_round);
        address_from(func, egraph, facts, &group, class);
        if trace {
            eprintln!(
                "[lsr]     {addr:?} -> param {param_idx} stepping by {step:?}, saves {saved}, \
                 serves {} address(es)",
                group.members.len()
            );
        }
        *room -= registers;
        crate::trace::fired(match step {
            Step::Const(_) => "lsr-pointer",
            Step::Value(_) => "lsr-pointer-runtime-step",
        });
        pointers.push(Pointer {
            class,
            addr,
            step,
            entry_value,
        });
    }
    pointers
}

/// The exit test with which the loop can do without its counter, when
/// carrying every group in `groups` as a pointer takes fewer instructions a round
/// than the counter does.
///
/// An address the encoding holds costs nothing beside a counter that something else
/// needs, and a pointer for it is an `add` and a register. The counter costs its own
/// `add`, and a sign extension where it may be negative, so it pays for as many new
/// pointers as that. Every part is decided before anything changes, since a loop left
/// with the pointers and the counter is worse than one left alone.
fn retire_counter(
    func: &Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    groups: &[Group],
    room: usize,
    extra_roots: &ExtraRoots,
) -> Option<ExitTest> {
    if groups.iter().all(|g| g.encoded == 0) {
        return None;
    }
    let counter = facts.ivs.iter().find(|iv| iv.step != 0)?.class;
    let is_extended = egraph.class(counter).ty == Type::I32
        && !bounded_induction_vars(func, egraph, facts.info, &|| &facts.shape.preds)
            .iter()
            .any(|&(class, _)| class == counter);
    let pays_for = 1 + usize::from(is_extended);
    let new_pointers = groups
        .iter()
        .filter(|g| g.encoded == g.members.len())
        .count();
    let registers: usize = groups.iter().map(|g| registers_for(g.step)).sum();
    if new_pointers >= pays_for || registers > room {
        return None;
    }

    let entry = entry_values(func, egraph, facts.info, &facts.edges)?;
    for group in groups {
        rebuild_at_entry(
            egraph,
            group.base,
            &entry,
            &facts.loop_defined,
            &mut HashMap::new(),
        )?;
        if !matches!(group.step, Step::Const(_)) {
            return None;
        }
    }
    let first = groups.first()?;
    let Step::Const(step) = first.step else {
        return None;
    };
    let carried = groups
        .iter()
        .flat_map(|g| g.members.iter().map(|&(member, _)| member))
        .collect();
    let test = exit_test::plan(
        func,
        egraph,
        facts,
        (first.base, step),
        &carried,
        extra_roots,
    )
    .ok()?;
    crate::trace::fired("lsr-counter-retired");
    Some(test)
}

/// Records what becomes of the loop's exit test, and prints it under `trace`.
fn report_exit_test(replaced: &Result<ExitTest, &'static str>, pointer: &Pointer, trace: bool) {
    match replaced {
        Ok(_) => crate::trace::fired("lsr-exit-test"),
        Err(why) if *why == TOO_FAR => crate::trace::fired("lsr-wrap-refused"),
        Err(_) => {}
    }
    if !trace {
        return;
    }
    match replaced {
        Ok(_) => eprintln!(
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
/// `per_round`. Returns the parameter and its index.
fn step_pointer(
    func: &mut Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    entry_value: ClassId,
    per_round: ClassId,
) -> (ClassId, u32) {
    let header_id = func.blocks[facts.info.header_idx].id;
    let param_idx = func.blocks[facts.info.header_idx].param_types.len() as u32;
    func.blocks[facts.info.header_idx]
        .param_types
        .push(Type::I64);
    let pointer = egraph.add_op(PureOp::BlockParam(header_id, param_idx, Type::I64), &[]);

    let next = egraph.add_op(PureOp::Add, &[pointer, per_round]);

    push_header_arg(func, facts.edges.preheader_idx, header_id, entry_value);
    for &latch_idx in &facts.edges.latch_indices {
        push_header_arg(func, latch_idx, header_id, next);
    }

    (pointer, param_idx)
}

/// Makes each address of the group `pointer` plus its constant offset, which instruction
/// selection folds into the access's addressing mode.
fn address_from(
    func: &mut Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    group: &Group,
    pointer: ClassId,
) {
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
    for &block_idx in &facts.info.body {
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
fn reduce_multiples(
    func: &mut Function,
    egraph: &mut EGraph,
    facts: &LoopFacts,
    mut room: usize,
    extra_roots: &mut ExtraRoots,
    trace: bool,
) -> usize {
    let LoopFacts {
        info: loop_info,
        edges,
        loop_defined,
        ..
    } = facts;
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
    /// How many of them an addressing mode holds as they are.
    encoded: usize,
}

/// The candidates grouped by the address they are a constant away from.
///
/// Groups of one step stay where the first of them appears, the one with the most members in
/// front. The others are a fixed distance from that one, and an access through it takes no
/// index. Loops over the same arrays then agree on it too, and with it on the distances.
///
/// `recs[i].a`, `.b`, `.c` and `.total` are one address plus 0, 4, 8 and 12:
/// linear forms with the same terms and different constants. A pointer for
/// each is four registers for what one pointer and four displacements encode,
/// `[p]` to `[p+12]`; reduced one by one they took `struct_fields`' update
/// loop from 4 spill instructions to 6.
fn group_by_base<'a>(candidates: impl Iterator<Item = &'a Candidate>) -> Vec<Group> {
    let mut groups: Vec<(Group, &Linear)> = Vec::new();
    for c in candidates {
        match groups
            .iter_mut()
            .find(|(g, form)| g.step == c.step && form.terms == c.form.terms)
        {
            Some((group, form)) => {
                if let Some(offset) = c.form.constant.checked_sub(form.constant) {
                    group.members.push((c.addr, offset));
                    group.encoded += usize::from(c.encoded);
                }
            }
            None => groups.push((
                Group {
                    base: c.addr,
                    step: c.step,
                    members: vec![(c.addr, 0)],
                    encoded: usize::from(c.encoded),
                },
                &c.form,
            )),
        }
    }
    let mut groups: Vec<Group> = groups.into_iter().map(|(g, _)| g).collect();
    let steps: Vec<Step> = groups.iter().map(|g| g.step).collect();
    let first_of = |step| steps.iter().position(|&s| s == step);
    groups.sort_by_key(|g| (first_of(g.step), std::cmp::Reverse(g.members.len())));
    groups
}

/// The address `addr` recomputed each iteration, had instead as `class`: a header parameter
/// that advances by `step`, or a fixed distance from one.
struct Pointer {
    class: ClassId,
    addr: ClassId,
    step: Step,
    /// What `addr` is on entry to the loop.
    entry_value: ClassId,
}

/// The addresses of loads and stores in the loop body that advance by the same amount
/// every round. Runtime steps come first, since each saves a multiply, then the
/// largest constant, so the widest stride is reduced when the budget is short.
fn affine_addresses(
    func: &Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    ivs: &[InductionVar],
    shape: &Shape,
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
            *every_round.entry(addr).or_default() |=
                runs_every_round(loop_info, &shape.order, block_idx);
        }
    }

    let largest: BTreeMap<ClassId, u64> =
        bounded_induction_vars(func, egraph, loop_info, &|| &shape.preds)
            .into_iter()
            .collect();

    let mut out: Vec<Candidate> = Vec::new();
    for addr in addresses {
        let encoded = is_addressing_mode(
            egraph,
            addr,
            ivs,
            &largest,
            invariants.param_steps,
            invariants.loop_defined,
            invariants.cache,
        );
        let stepping = || ivs.iter().filter(|iv| iv.step != 0);
        let candidate = stepping()
            .find_map(|iv| constant_step(egraph, addr, iv, invariants))
            .or_else(|| {
                if !every_round[&addr] {
                    return None;
                }
                stepping().find_map(|iv| runtime_step(egraph, addr, iv, invariants))
            });
        let candidate = candidate.filter(|c| !ivs.iter().any(|iv| c.is_a_step_of(iv)));
        out.extend(candidate.map(|c| Candidate { encoded, ..c }));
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
        encoded: false,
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
    Some(Candidate {
        addr,
        step,
        form,
        encoded: false,
    })
}

/// An address the loop recomputes, how far it moves each iteration, and its
/// linear form in the counter.
struct Candidate {
    /// An addressing mode holds it, so that recomputing it costs at most a sign
    /// extension and a pointer in its place costs a register.
    encoded: bool,
    addr: ClassId,
    step: Step,
    form: Linear,
}

impl Candidate {
    /// Whether this is `iv` itself, or a constant past it: a pointer the program steps,
    /// which is all a new one would be.
    fn is_a_step_of(&self, iv: &InductionVar) -> bool {
        self.form.terms.len() == 1 && self.form.coefficient(iv.class) == 1
    }
}

/// How many classes the loop body recomputes to build `c`, not counting the
/// induction variable it is built from.
///
/// This is what the reduction removes, and it is the count that says whether a
/// pointer is worth a register on a loop that has none spare.
fn recomputed_classes(egraph: &EGraph, c: ClassId, facts: &LoopFacts) -> usize {
    let mut invariant_cache = HashMap::new();
    let mut seen: BTreeSet<ClassId> = BTreeSet::new();
    let mut stack = vec![c];
    while let Some(cid) = stack.pop() {
        let cid = egraph.unionfind.find_immutable(cid);
        if cid == ClassId::NONE || !seen.insert(cid) {
            continue;
        }
        if is_invariant(
            egraph,
            cid,
            &facts.param_steps,
            &facts.loop_defined,
            &mut invariant_cache,
        ) {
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

/// Whether `c` is `base + iv * scale`, which one `[base + index*scale]` encodes, or
/// `base + (iv + k) * scale`, whose constant goes in the displacement. The second needs
/// `iv + k` not to wrap: `sext(iv + k)` is then `iv + k`, and `largest` holds the
/// greatest value of each counter that is never negative.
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
    largest: &BTreeMap<ClassId, u64>,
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

    ivs.iter().filter(|iv| iv.step != 0).any(|iv| {
        let Some(offset) = increment_of(egraph, index, iv.class) else {
            return false;
        };
        let max = (1i128 << (egraph.class(iv.class).ty.bit_width() - 1)) - 1;
        offset == 0
            || largest
                .get(&iv.class)
                .is_some_and(|&most| i128::from(most) + i128::from(offset) <= max)
    })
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
