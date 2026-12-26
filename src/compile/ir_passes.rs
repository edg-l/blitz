//! The IR half of the pipeline: every pass from the frontend's graph to one
//! chosen node per value, and the linear form that choice takes.

use std::collections::BTreeMap;

use crate::egraph::build::rebuild_with_rules;
use crate::egraph::cost::CostModel;
use crate::egraph::egraph::EGraph;
use crate::egraph::extract::{ExtractPolicy, ExtractionResult, extract_with_policy};
use crate::ir::effectful::BlockId;
use crate::ir::function::Function;
use crate::ir::op::ClassId;

use super::alias::AliasInfo;
use super::canon::canonicalize_class_refs;
use super::cfg::{
    collect_roots, commit_block_param_vregs, commit_effectful_vregs, commit_terminator_arg_vregs,
};
use super::linearize::{Linearized, linearize};
use super::{
    CompileError, CompileOptions, DiagnosticSink, availability, block_join, branch_cond,
    branch_facts, carry, closed_form, dce, dse, exit_edges, forward, ifconv, indvar, licm,
    linear_loop, load_hoist, lsr, mask_sink, phi_removal, range_check, reassociate, sccp,
    specialize, split_rounds, store_join, unroll, vectorize, xor_tables,
};

/// Which class names each block parameter, beside the chosen node per class.
type ExtractionOutput = (BlockParamClasses, ExtractionResult);

/// The class each `(block, parameter index)` names.
pub(crate) type BlockParamClasses = BTreeMap<(BlockId, u32), ClassId>;

/// Classes past which the rewritten graph is reported as a blowup rather than
/// compiled. A kernel has hundreds; this is a guard against a rule pair that
/// keeps building, not a budget any input is meant to approach.
const MAX_CLASSES: usize = 500_000;

/// Rewrite the e-graph by rebuilding it with every rule running as each node is
/// created, then point everything that names a class -- the effectful ops, the
/// function's parameters, LICM's hoisted roots -- at the rebuilt graph.
fn rewrite_egraph(
    func: &mut Function,
    egraph: &mut EGraph,
    extra_roots: &mut licm::ExtraRoots,
) -> Result<(), CompileError> {
    let mut roots = collect_roots(func, egraph);
    roots.extend(egraph.block_param_classes().values().copied());
    roots.extend(func.param_class_ids.iter().copied());
    roots.extend(extra_roots.values().flatten().copied());
    let rebuilt = rebuild_with_rules(egraph, &roots);

    rebuilt.rename_in(func, egraph);
    for class in extra_roots.values_mut().flatten() {
        rebuilt.rename(class, egraph);
    }
    *egraph = rebuilt.egraph;

    if egraph.class_count() > MAX_CLASSES {
        return Err(CompileError::new(
            "egraph",
            &func.name,
            format!(
                "e-graph blowup: {} classes after rewriting (limit: {MAX_CLASSES})",
                egraph.class_count()
            ),
        ));
    }
    Ok(())
}

/// Run the e-graph rewrite rules and cost-based extraction (phases 1-2).
fn run_egraph_and_extract(
    func: &mut Function,
    egraph: &mut EGraph,
    extra_roots: &mut licm::ExtraRoots,
    opts: &CompileOptions,
) -> Result<ExtractionOutput, CompileError> {
    // Before the rules run, so what they added is readable off the pair. No
    // extraction choices exist yet: nothing has a machine form to win with.
    crate::egraph::dump::dump(
        egraph,
        &func.name,
        "before-rewrite",
        &CostModel::new(),
        None,
    );
    rewrite_egraph(func, egraph, extra_roots)?;
    // Again, because the rules are what prove most arguments constant: an
    // argument that was `x * 0` on the way in is a constant now. What a removed
    // parameter's uses fold to is the rules' to find, so they run again.
    if opts.enable_sccp && sccp::run_sccp(func, egraph) {
        crate::trace::fired("sccp");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("sccp", func, egraph);
        rewrite_egraph(func, egraph, extra_roots)?;
    }

    extract_from_egraph(func, egraph, opts)
}

/// Choose one node per class, and say which class names each block parameter.
///
/// Separate from the rewriting above because removing a block parameter changes
/// both answers -- the numbering the `BlockParam` nodes carry and the roots the
/// CFG names -- without changing anything the rules would rewrite, so
/// [`linearize_function`] extracts again rather than rewriting again.
fn extract_from_egraph(
    func: &Function,
    egraph: &EGraph,
    opts: &CompileOptions,
) -> Result<ExtractionOutput, CompileError> {
    let block_param_map = egraph.block_param_classes();

    let mut all_roots = collect_roots(func, egraph);
    all_roots.extend(block_param_map.values().copied());
    all_roots.sort_by_key(|c| c.0);
    all_roots.dedup();

    let cost_model = CostModel::for_function(&func.name);
    let policy = if opts.enable_cost_extraction {
        ExtractPolicy::Cheapest
    } else {
        ExtractPolicy::FirstLegal
    };
    let refused = availability::too_late(func, egraph, &all_roots, &cost_model);
    let mut extraction = extract_with_policy(egraph, &all_roots, &cost_model, policy, &refused)
        .map_err(|e| CompileError::new("extraction", &func.name, e.to_string()))?;
    extraction.compare_masks_in_use(egraph, &all_roots, &refused);

    // After the rewrite, which is the one point where every
    // alternative exists side by side and extraction has said which it wants.
    crate::egraph::dump::dump(
        egraph,
        &func.name,
        "after-rewrite",
        &cost_model,
        Some(&extraction.choices),
    );

    Ok((block_param_map, extraction))
}

/// Write linearization's choice of VReg for every block argument and every
/// effectful-op operand into the CFG.
///
/// From here a block argument is a VReg the terminator names, not a class every
/// consumer resolves for itself, and the same holds for the address a `Load`
/// reads. Before scheduling, so the schedules are built from what this wrote,
/// and before the splitter, whose operand rewriting is what makes a pressure
/// decision stick.
fn commit_args(
    func: &mut Function,
    egraph: &EGraph,
    lin: &Linearized,
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
) -> Result<(), CompileError> {
    let mut rpo_pos = vec![0usize; func.blocks.len()];
    for (pos, &idx) in lin.rpo_order.iter().enumerate() {
        rpo_pos[idx] = pos;
    }
    // The parameters first: a terminator argument that *is* a parameter of its
    // target resolves through the VReg that block states, so the destination end
    // has to be committed before the argument end reads it.
    commit_block_param_vregs(func, &lin.block_param_vregs);
    commit_terminator_arg_vregs(
        func,
        egraph,
        &lin.class_to_vreg,
        &lin.block_snapshots,
        block_param_map,
        &rpo_pos,
    )
    .map_err(|message| CompileError::new("terminator-args", &func.name, message))?;
    commit_effectful_vregs(func, egraph, &lin.block_snapshots, &lin.folded_addrs)
        .map_err(|message| CompileError::new("effectful-operands", &func.name, message))
}

/// What the IR-level passes hand to the machine-level half of the pipeline.
pub(super) struct IrPasses {
    pub extra_roots: licm::ExtraRoots,
    pub block_param_map: BlockParamClasses,
    pub extraction: ExtractionResult,
}

/// Drops the loads whose value a register already holds.
fn forward_loads(func: &mut Function, egraph: &mut EGraph, opts: &CompileOptions, stage: &str) {
    if !opts.enable_store_forwarding {
        return;
    }
    if forward::run_forwarding(func, egraph, &AliasInfo::new()) > 0 {
        crate::trace::fired("store-forwarding");
        canonicalize_class_refs(func, egraph);
    }
    crate::verify::verify_stage(stage, func, egraph);
}

/// Runs apart the round in which a loop's choices change.
fn split_rounds_apart(func: &mut Function, egraph: &mut EGraph, opts: &CompileOptions) {
    if opts.enable_split_rounds && split_rounds::run_split_rounds(func, egraph) {
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("split-rounds", func, egraph);
        straighten_single_rounds(func, egraph, opts);
    }
}

/// Makes straight code of the loops the vectorizer left with one round or none, and has what one stores
/// reach what the next one loads.
fn straighten_single_rounds(func: &mut Function, egraph: &mut EGraph, opts: &CompileOptions) {
    if !opts.enable_unroll {
        return;
    }
    let mut changed = false;
    while unroll::run_single_rounds(func, egraph) {
        changed = true;
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("single-rounds", func, egraph);
        // The counter of the loop behind it, over the elements that are left over, then starts
        // from a constant. The next turn finds that it runs no round.
        if !opts.enable_sccp || !sccp::run_sccp(func, egraph) {
            break;
        }
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("sccp-single-rounds", func, egraph);
    }
    if !changed {
        return;
    }
    forward_loads(func, egraph, opts, "forwarding-single-rounds");
    if opts.enable_dse && dse::drop_unread_locals(func, egraph, &AliasInfo::new()) > 0 {
        crate::trace::fired("dse");
        crate::verify::verify_stage("dse-single-rounds", func, egraph);
    }
}

/// Joins each block with the only one it jumps to, where nothing else does. It runs after every pass
/// that reads a loop by the blocks the frontend gave it.
fn join_blocks(
    func: &mut Function,
    egraph: &mut EGraph,
    opts: &CompileOptions,
    extra_roots: &mut licm::ExtraRoots,
) {
    if !opts.enable_block_join || !block_join::run_block_join(func, egraph, extra_roots) {
        return;
    }
    crate::trace::fired("block-join");
    canonicalize_class_refs(func, egraph);
    crate::verify::verify_stage("block-join", func, egraph);
    // Two stores to one place are in one block now that were not before.
    if opts.enable_dse && dse::run_dse(func, egraph, &AliasInfo::new()) > 0 {
        crate::trace::fired("dse");
        crate::verify::verify_stage("dse-joined", func, egraph);
    }
}

/// Moves stores that end every way into a join to the join.
fn join_stores(func: &mut Function, egraph: &mut EGraph, opts: &CompileOptions, stage: &str) {
    if opts.enable_store_join && store_join::run_store_join(func, egraph) {
        crate::trace::fired("store-join");
        crate::verify::verify_stage(stage, func, egraph);
    }
}

/// Run every IR-level pass: forwarding, DSE, LICM, rewriting and extraction, DCE2.
///
/// Each merging pass is followed by [`canonicalize_class_refs`], and each pass
/// boundary by a `BLITZ_VERIFY` check naming that stage.
pub(super) fn run_ir_passes(
    func: &mut Function,
    egraph: &mut EGraph,
    opts: &CompileOptions,
    sink: &mut Option<&mut dyn DiagnosticSink>,
) -> Result<IrPasses, CompileError> {
    crate::verify::verify_stage("ir-entry", func, egraph);

    // Before forwarding, which then hands the stored value to a load after the join, and
    // before if-conversion, which takes an arm only once it has no store.
    join_stores(func, egraph, opts, "store-join");

    // Store-to-load / load-to-load forwarding: pre-LICM so
    // hoisting and the rewrite both benefit from fewer memory ops.
    forward_loads(func, egraph, opts, "forwarding");

    // Dead store elimination: runs after forwarding (more forwarded loads =
    // fewer pending-store "observed by load" cancellations = more kills).
    if opts.enable_dse {
        let alias = AliasInfo::new();
        let unread = dse::drop_unread_locals(func, egraph, &alias);
        if dse::run_dse(func, egraph, &alias) + unread > 0 {
            crate::trace::fired("dse");
        }
        crate::verify::verify_stage("dse", func, egraph);
    }

    // A branch on a materialized condition reads the condition. Before
    // if-conversion, so the branches it judges are the real ones.
    if opts.enable_branch_cond && branch_cond::run_branch_cond(func, egraph) {
        crate::trace::fired("branch-cond");
        crate::verify::verify_stage("branch-cond", func, egraph);
    }

    // A copy of the loop per state. Before if-conversion, which would turn the
    // choice between two next states into a `Select` no copy can be named by.
    if opts.enable_specialize && specialize::run_specialize(func, egraph) {
        crate::trace::fired("specialize");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("specialize", func, egraph);
    }

    // If-conversion: before LICM, so loop detection sees the arms gone, and
    // before the rewrite, which chooses each `Select`'s machine form.
    if opts.enable_ifconv && ifconv::run_ifconv(func, egraph) {
        crate::trace::fired("ifconv");
        crate::verify::verify_stage("ifconv", func, egraph);
    }

    // Parameters that carry one value. Before the vectorizer and LICM, which
    // both count every header parameter as loop-defined: a value a loop
    // carries unchanged is a header parameter until this runs -- an outer
    // loop's counter threaded through the inner header is one, and the outer
    // loop's back edge then steps the copy -- and an invariant computed from it
    // is recomputed in the body instead of hoisted. Before the rules, so a
    // constant is one they fold through.
    if opts.enable_sccp && sccp::run_sccp(func, egraph) {
        crate::trace::fired("sccp");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("sccp", func, egraph);
        // Again: an index threaded through a join as a parameter of its own was a different
        // address on each side of it until now.
        join_stores(func, egraph, opts, "store-join-sccp");
        forward_loads(func, egraph, opts, "forwarding-sccp");
        if opts.enable_dse && dse::drop_unread_locals(func, egraph, &AliasInfo::new()) > 0 {
            crate::trace::fired("dse");
            crate::verify::verify_stage("dse-sccp", func, egraph);
        }
    }

    // A short loop, once per value of its counter. After SCCP: until it runs, a
    // counter threaded through the inner loop's header is not one. It runs again on the
    // copies, where what the counter decides is a constant. Before the vectorizer, which
    // takes the inner loops this gives a constant stride and the outer ones it makes flat.
    if opts.enable_unroll && unroll::run_unroll(func, egraph) {
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("unroll", func, egraph);
        if opts.enable_sccp && sccp::run_sccp(func, egraph) {
            canonicalize_class_refs(func, egraph);
            crate::verify::verify_stage("sccp-unrolled", func, egraph);
        }
    }

    // The round in which a choice by the counter comes out differently, apart. After the unroller,
    // which decides every such choice in the loops it takes.
    split_rounds_apart(func, egraph, opts);

    // A total masked every iteration, masked where it is read. After
    // if-conversion, so a conditional step is a `Select` it can look through,
    // and before the vectorizer, which is left a plain sum.
    if opts.enable_mask_sink && mask_sink::run_mask_sink(func, egraph) {
        crate::trace::fired("mask-sink");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("mask-sink", func, egraph);
    }

    // A loop that only counts and sums, computed instead. After mask sinking, which
    // leaves a masked total a plain sum, and before the vectorizer, which would take
    // the loop first.
    if opts.enable_closed_form && closed_form::run_closed_form(func, egraph) {
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("closed-form", func, egraph);
    }

    // Loads that every round repeats. Before the vectorizer and LICM, to which an address or a
    // bound behind a pointer then is a value from outside the loop.
    if opts.enable_load_hoist && load_hoist::run_load_hoist(func, egraph) {
        crate::trace::fired("load-hoist");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("load-hoist", func, egraph);
    }

    // Counted loops a vector at a time. Before LICM, so a splat of an
    // invariant is hoisted out of the vector loop like any other invariant, and
    // before the rewrite for the same reason LICM is: the rules then choose the
    // SSE2 forms of every lane op, and fold what is left of the address
    // arithmetic into the addressing modes around it.
    if opts.enable_vectorize && opts.sse {
        vectorize::run_vectorize(func, egraph);
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("vectorize", func, egraph);
        straighten_single_rounds(func, egraph, opts);
    }

    // A CRC's bit loop, unrolled by now, read from two small tables. After the vectorizer,
    // which would rather have the shifts, and before LICM, which hoists the tables'
    // addresses.
    if opts.enable_xor_tables && xor_tables::run_xor_tables(func, egraph) {
        crate::trace::fired("xor-tables");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("xor-tables", func, egraph);
    }

    // The same for a loop the unroller left, whatever number of values it carries.
    if opts.enable_linear_loop && linear_loop::run_linear_loop(func, egraph) {
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("linear-loop", func, egraph);
    }

    // LICM: detect loops, insert preheaders, identify invariant classes.
    let mut extra_roots = if opts.enable_licm {
        let roots = licm::run_licm(func, egraph);
        if !roots.is_empty() {
            crate::trace::fired("licm");
        }
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("licm", func, egraph);
        roots
    } else {
        Default::default()
    };

    // A load of what the previous iteration stored takes the stored value from
    // a register. After LICM, whose preheaders it seeds from, and before LSR,
    // which would otherwise turn the dropped load's address into a pointer.
    if opts.enable_carry && carry::run_carry(func, egraph) {
        crate::trace::fired("carry");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("carry", func, egraph);
    }

    // A loop's sums, with what the previous round left added last. After carrying, which
    // is what puts a stored value on such a chain, and before LSR for the same reason the
    // passes above are: a total is never an address.
    if opts.enable_reassociate && reassociate::run_reassociate(func, egraph, &mut extra_roots) {
        crate::trace::fired("reassociate");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("reassociate", func, egraph);
    }

    // Loop strength reduction: an address recomputed from the induction
    // variable becomes a pointer the loop carries. Before the rewrite for the
    // same reason LICM is -- what it leaves behind is a plain `add` on the back
    // edge, which the rules then fold into the addressing modes around it.
    if opts.enable_lsr {
        lsr::run_lsr(func, egraph, &mut extra_roots);
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("lsr", func, egraph);
    }

    // After every pass that reads a loop's exit test, which knows a counter
    // compared with its bound and not a difference compared with zero.
    if opts.enable_branch_cond && branch_cond::run_zero_tests(func, egraph) {
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("zero-tests", func, egraph);
    }

    // After every pass that reads a loop's index as a sign extension, and before range checks,
    // which take one of the two branches that prove a sign.
    if opts.enable_branch_facts && branch_facts::run_branch_facts(func, egraph, &extra_roots) {
        crate::trace::fired("branch-facts");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("branch-facts", func, egraph);
    }

    // After every pass that reads a loop's exit test, for the same reason, and before blocks
    // are joined, which makes one of the two that a range check leaves.
    if opts.enable_range_check && range_check::run_range_checks(func, egraph) {
        crate::trace::fired("range-check");
        canonicalize_class_refs(func, egraph);
        crate::verify::verify_stage("range-check", func, egraph);
    }

    // After every pass that reads the one block a loop leaves to, and before blocks are
    // joined, which takes the new block into its target where nothing else enters it.
    if opts.enable_exit_edges && exit_edges::run_exit_edges(func, egraph) {
        crate::trace::fired("exit-edges");
        crate::verify::verify_stage("exit-edges", func, egraph);
    }

    join_blocks(func, egraph, opts, &mut extra_roots);

    // Last before the rewrite, so it sees the loops every pass above has
    // finished reshaping, and the rules see its facts from their first round.
    if opts.enable_index_range {
        indvar::record_counter_ranges(func, egraph);
    }

    // Phases 1-2: E-graph rewrites and cost-based extraction.
    // Extraction only reads `func`; DCE2 below needs it mutable again.
    let (block_param_map, extraction) =
        run_egraph_and_extract(func, egraph, &mut extra_roots, opts)?;
    canonicalize_class_refs(func, egraph);
    crate::verify::verify_stage(crate::verify::REWRITE_STAGE, func, egraph);

    if let Some(s) = sink.as_mut() {
        s.phase_stats(
            "egraph",
            &format!(
                "classes={}, nodes={}",
                egraph.class_count(),
                egraph.node_count()
            ),
        );
        s.phase_stats(
            "extraction",
            &format!("classes_extracted={}", extraction.choices.len()),
        );
    }

    // DCE2: constant branch folding, unreachable block elimination, dead loads.
    // Must run before the caller freezes `func` and builds index-keyed structures.
    //
    // The CFG half runs at every level. It is not an optimization the level
    // buys: a block no path reaches costs the scheduler, the splitter and the
    // allocator their full price for code that cannot run, and compile time
    // grows with blocks times classes.
    // Only the dead-load half is gated, because only that one takes a read
    // away from a value someone might want to look at.
    let extra_roots = {
        let roots = dce::run_dce2(func, egraph, &extraction, extra_roots, opts.enable_dce);
        crate::verify::verify_stage("dce2", func, egraph);
        roots
    };

    Ok(IrPasses {
        extra_roots,
        block_param_map,
        extraction,
    })
}

/// The function in linear form, with the extraction it was made from.
pub(super) struct LinearFunction {
    pub lin: Linearized,
    pub block_param_map: BlockParamClasses,
    pub extraction: ExtractionResult,
}

/// Gives each value of the extracted function its VRegs, block by block, and
/// commits the choice into the CFG.
///
/// One e-class can become several VRegs here, and every later question about
/// which register carries a class is a question about what this returned.
///
/// Linearizes a second time when a trivial block parameter is removed. The block
/// that loses one has to name the class directly, and whether that needs the
/// class emitted again there is linearization's decision.
pub(super) fn linearize_function(
    func: &mut Function,
    egraph: &mut EGraph,
    passes: IrPasses,
    opts: &CompileOptions,
) -> Result<LinearFunction, CompileError> {
    let IrPasses {
        extra_roots,
        mut block_param_map,
        mut extraction,
    } = passes;
    let mut lin = linearize(func, egraph, &extraction, &block_param_map, &extra_roots);
    commit_args(func, egraph, &lin, &block_param_map)?;

    if opts.enable_phi_removal {
        // Tier 2 first, tier 1 as the fallback, and within each a few rounds of
        // dropping whichever block the acceptance test names. The test is a
        // property of the whole removal, so without the retry one bad parameter
        // costs the function every removal the rest of it had earned.
        const RETRIES: usize = 3;
        'tiers: for tier2 in [true, false] {
            let mut removal = phi_removal::find_trivial_params(
                func,
                egraph,
                &lin,
                &extraction,
                &block_param_map,
                tier2,
            );
            for round in 0..=RETRIES {
                if removal.is_empty() {
                    continue 'tiers;
                }
                // Kept so the removal can be undone: whether it was legal is a
                // question only the re-linearization answers.
                let saved_func = func.clone();
                let saved_egraph = egraph.clone();

                phi_removal::apply(func, egraph, &removal);
                canonicalize_class_refs(func, egraph);
                crate::verify::verify_stage("phi-removal", func, egraph);
                // The chosen node for a parameter's class carried its old
                // position, and a removed parameter has no node at all now.
                let (new_map, new_extraction) = extract_from_egraph(func, egraph, opts)?;
                let pinned = removal.pinned_roots(egraph, &extra_roots);
                let new_lin = linearize(func, egraph, &new_extraction, &new_map, &pinned);

                let offenders = phi_removal::barrier_offenders(func, &new_lin);
                if offenders.is_empty() {
                    block_param_map = new_map;
                    extraction = new_extraction;
                    lin = new_lin;
                    commit_args(func, egraph, &lin, &block_param_map)?;
                    crate::trace::fired("phi-removal");
                    if crate::trace::enabled_for("phi", &func.name) {
                        tracing::debug!(
                            target: "blitz::phi",
                            "[{}] tier{}: removed {} parameter(s) across {} block(s) in round {round}",
                            func.name,
                            if tier2 { "1+2" } else { "1" },
                            removal.removed,
                            removal.keep.len(),
                        );
                    }
                    break 'tiers;
                }
                *func = saved_func;
                *egraph = saved_egraph;
                if round == RETRIES {
                    break;
                }
                removal = removal.without(func, &offenders);
            }
        }
    }

    Ok(LinearFunction {
        lin,
        block_param_map,
        extraction,
    })
}
