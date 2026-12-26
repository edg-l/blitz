//! A load of one address that nothing in the loop writes is made once, in front of the loop.
//!
//! LICM moves values, and a load is an effect of its block, so `a[i]` in a loop over `j`, or a
//! length behind a pointer, was loaded again on every round. What has to hold:
//!
//! - **The address is the same on every round.**
//! - **Nothing in the loop may write it**: no store that [`AliasInfo::may_alias`] it, no volatile
//!   or atomic access, and no call, unless it is in a slot that only this function reaches.
//! - **The program makes the load anyway**, or can make it safely, which is [`Entry::seed`]'s
//!   question.
//!
//! Inner loops come first: what leaves one is in the body of the loop around it then.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::ir::effectful::BlockId;
use crate::ir::function::Function;
use crate::ir::op::ClassId;
use crate::ir::types::Type;

use super::alias::AliasInfo;
use super::cfg::predecessor_indices;
use super::entry_loads::{
    Access, Entry, accesses, entry_test, make_seeds, remove_ops, replace_load,
};
use super::indvar::{entry_values, header_edges, induction_vars, is_invariant, rebuild_at_entry};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

/// Makes the loads that a loop repeats in front of it. Returns whether there was one.
pub(super) fn run_load_hoist(func: &mut Function, egraph: &mut EGraph) -> bool {
    let mut loops = detect_loops(func);
    if loops.is_empty() {
        return false;
    }
    let trace = crate::trace::enabled_for("load-hoist", &func.name);
    let alias = AliasInfo::with_private_slots(func, egraph);
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    let mut changed = false;
    // `detect_loops` orders headers outermost first.
    while let Some(at) = loops
        .iter()
        .rposition(|l| !seen.contains(&func.blocks[l.header_idx].id))
    {
        let header = func.blocks[loops[at].header_idx].id;
        let blocks = func.blocks.len();
        let hoisted = hoist(func, egraph, &loops[at], &alias);
        if trace {
            eprintln!("[load-hoist] fn={} b{header}: {hoisted}", func.name);
        }
        changed |= hoisted > 0;
        // An address that one of them gave is the same on every round now too.
        if hoisted == 0 {
            seen.insert(header);
        }
        if func.blocks.len() != blocks {
            loops = detect_loops(func);
        }
    }
    changed
}

/// Hoists the loads out of one loop whose address is known in front of it. Returns their number.
fn hoist(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    alias: &AliasInfo,
) -> usize {
    if loop_info.header_idx == 0 {
        return 0;
    }
    let loop_defined = collect_loop_defined_classes(func, egraph, loop_info);
    let loads = unwritten(func, egraph, loop_info, &loop_defined, alias);
    if loads.is_empty() {
        return 0;
    }
    let Some(edges) = header_edges(func, egraph, loop_info) else {
        return 0;
    };
    let Some(entry) = entry_values(func, egraph, loop_info, &edges) else {
        return 0;
    };
    let test = entry_test(func, egraph, loop_info, &entry, &loop_defined);
    if test.as_ref().is_some_and(|test| test.known == Some(false)) {
        return 0;
    }
    let preds = predecessor_indices(func);
    let at = Entry {
        preheader: edges.preheader_idx,
        header: func.blocks[loop_info.header_idx].id,
        test: test.as_ref(),
        preds: &preds,
    };
    // One load for every one of the same address, wherever in the loop the others are.
    let mut seeded = Vec::new();
    let mut readers: BTreeMap<(ClassId, Type), Vec<Access>> = BTreeMap::new();
    let mut memo = HashMap::new();
    for load in loads {
        let addr = rebuild_at_entry(egraph, load.addr, &entry, &loop_defined, &mut memo);
        if let Some(addr) = addr {
            let place = (egraph.find_immutable(addr), load.ty.clone());
            readers.entry(place).or_default().push(load);
        }
    }
    let mut groups = Vec::new();
    for ((addr, _), loads) in readers {
        let found = loads
            .iter()
            .find_map(|load| Some((load.clone(), at.seed(func, egraph, load, addr)?)));
        if let Some(found) = found {
            seeded.push(found);
            groups.push(loads);
        }
    }
    if seeded.is_empty() {
        return 0;
    }
    let (_, values) = make_seeds(func, egraph, edges.preheader_idx, test, &seeded);
    let mut removed = Vec::new();
    for (loads, value) in groups.into_iter().zip(values) {
        for load in loads {
            replace_load(egraph, &load, value);
            removed.push((load.block, load.op));
        }
    }
    remove_ops(func, &mut removed);
    removed.len()
}

/// The loads of the loop at an address that is the same on every round and that nothing in
/// the loop writes.
fn unwritten(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    loop_defined: &BTreeSet<ClassId>,
    alias: &AliasInfo,
) -> Vec<Access> {
    let Ok(found) = accesses(func, loop_info) else {
        return Vec::new();
    };
    let steps: BTreeMap<ClassId, i64> = induction_vars(func, egraph, loop_info)
        .iter()
        .map(|iv| (iv.class, iv.step))
        .collect();
    let mut cache = HashMap::new();
    let mut loads = found.loads;
    loads.retain(|load| {
        is_invariant(egraph, load.addr, &steps, loop_defined, &mut cache)
            && (!found.calls || alias.is_private(load.addr, egraph))
            && !found
                .stores
                .iter()
                .any(|store| alias.may_alias(store.addr, load.addr, egraph))
    });
    loads
}
