pub mod callgraph;
mod direct;
pub mod remap;
pub mod transform;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use crate::compile::CompileOptions;
use crate::compile::dead_arms::remove_dead_arms;
use crate::egraph::EGraph;
use crate::ir::function::{Function, Inlining, Linkage};

use callgraph::{CallFacts, addresses_taken, build_call_graph, should_inline, topological_order};
use direct::{agrees, name_callees};
use transform::{inline_call_site, inline_tail_call};

use crate::compile::tail_call::is_must_tail;

/// How many callees of the largest size, `max_inline_nodes`, one function may take in. Smaller ones
/// count by their nodes. A function with more nodes than that may take in as many as it has.
const MAX_FULL_SIZE_CALLEES: usize = 100;

/// The nodes of a callee that its call takes as much code as: the arguments put into registers, the
/// call, and what the caller keeps across it. One this small is inlined whatever the budget.
const NODES_OF_A_CALL: usize = 12;

/// Inline function calls across a module, then eliminate dead functions.
///
/// A function is dead that is [`Linkage::Local`], or any but `main` with `opts.whole_program`,
/// and that nothing leads to. Those `in_data` names, whose addresses the module's data holds,
/// are kept.
pub fn inline_module(
    functions: &mut Vec<Function>,
    opts: &CompileOptions,
    in_data: &BTreeSet<&str>,
) {
    if !opts.enable_inlining {
        return;
    }

    let mut call_graph = build_call_graph(functions);
    // Build a name->index map for callee lookup.
    let func_names: BTreeMap<String, usize> = functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();
    let facts_of = |call_graph: &BTreeMap<_, _>, functions: &[Function]| {
        CallFacts::new(call_graph, |name, callers| {
            let callee = func_names.get(name).map(|&at| &functions[at]);
            callee.is_some_and(|callee| should_inline(callee, callers, opts))
        })
    };
    let mut facts = facts_of(&call_graph, functions);
    let all_names: Vec<String> = functions.iter().map(|f| f.name.clone()).collect();
    // Only what is to be inlined has to be ready before its callers, and no cycle is left in that.
    let mut before = call_graph.clone();
    for callees in before.values_mut() {
        callees.retain(|callee| facts.comes_to_an_end(callee));
    }
    let order = topological_order(&before, &all_names);

    // Process functions bottom-up: callees before callers.
    for func_name in &order {
        let Some(&caller_idx) = func_names.get(func_name) else {
            continue; // external, not defined
        };

        // The nodes that inlining may still add to this function. What asked to be inlined is
        // not counted.
        let own = functions[caller_idx]
            .egraph
            .as_ref()
            .map_or(0, EGraph::node_count);
        let mut budget = own.max(opts.max_inline_nodes * MAX_FULL_SIZE_CALLEES);

        loop {
            // What was inlined last may be handed the function it is to call.
            let named = name_callees(functions, caller_idx, &func_names);
            let calls = call_graph.entry(func_name.clone()).or_default();
            let known = calls.len();
            calls.extend(named);
            if calls.len() > known {
                facts = facts_of(&call_graph, functions);
            }

            // Scan blocks for a Call op to inline.
            let mut found = None;
            for (block_idx, block) in functions[caller_idx].blocks.iter().enumerate() {
                for (op_idx, op) in block.ops.iter().enumerate() {
                    if let crate::ir::effectful::EffectfulOp::Call { callee, .. } = op
                        && let Some(&callee_idx) =
                            callee.symbol().and_then(|name| func_names.get(name))
                    {
                        if callee_idx == caller_idx {
                            continue; // self-recursion
                        }
                        let callee = &functions[callee_idx];
                        // A call can pass more than the callee names, or less.
                        if !agrees(op, callee) || !facts.comes_to_an_end(&callee.name) {
                            continue;
                        }
                        let caller_count = facts.caller_count(&callee.name);
                        let nodes = callee.egraph.as_ref().map_or(0, EGraph::node_count);
                        let free = callee.inlining == Inlining::Always || nodes <= NODES_OF_A_CALL;
                        if (free || budget > 0) && should_inline(callee, caller_count, opts) {
                            found = Some((block_idx, op_idx, callee_idx));
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }

            let Some((block_idx, op_idx, callee_idx)) = found else {
                break; // no more inlining opportunities
            };

            let callee_clone = functions[callee_idx].clone();
            let nodes = callee_clone.egraph.as_ref().map_or(0, EGraph::node_count);
            if callee_clone.inlining != Inlining::Always && nodes > NODES_OF_A_CALL {
                // The only call to a function moves its code and adds none, whatever its size.
                budget = budget.saturating_sub(
                    nodes.min(opts.max_inline_nodes * callgraph::room(&callee_clone)),
                );
            }
            let caller = &mut functions[caller_idx];
            // The tail calls of the callee then are the caller's, and stay ones.
            if is_must_tail(&caller.blocks[block_idx].ops[op_idx]) {
                inline_tail_call(caller, block_idx, &callee_clone);
            } else {
                inline_call_site(caller, block_idx, op_idx, &callee_clone);
            }
            crate::trace::fired(if facts.is_recursive(&callee_clone.name) {
                "inline-in-cycle"
            } else {
                "inline"
            });
        }
        if let Some(egraph) = &mut functions[caller_idx].egraph {
            egraph.rebuild();
        }
        // Before its callers ask how large it is.
        if opts.enable_sccp && remove_dead_arms(&mut functions[caller_idx]) {
            crate::trace::fired("dead-arms");
        }
    }

    eliminate_dead_functions(functions, opts.whole_program, in_data);
}

/// Removes the functions that nothing leads to: no call and no address in a function that is
/// kept, nor the module's data.
fn eliminate_dead_functions(
    functions: &mut Vec<Function>,
    whole_program: bool,
    in_data: &BTreeSet<&str>,
) {
    // Another object can name each function that is not local. In a whole program there is
    // none, and only the start of the program calls into this one.
    let only_main = whole_program && functions.iter().any(|f| f.name == "main");
    // A linker script or the ends of a section can lead to what has one of its own.
    let is_root = |f: &Function| {
        f.name == "main" && only_main
            || f.linkage != Linkage::Local && !only_main
            || f.placement.section.is_some()
            || in_data.contains(f.name.as_str())
    };
    if functions.iter().all(is_root) {
        return;
    }

    let mut leads_to = build_call_graph(functions);
    for func in functions.iter() {
        let reached = leads_to.entry(func.name.clone()).or_default();
        reached.extend(addresses_taken(func).into_iter().cloned());
    }
    let roots = functions.iter().filter(|f| is_root(f));
    let mut worklist: Vec<_> = roots.map(|f| f.name.clone()).collect();
    let mut reachable = BTreeSet::new();
    while let Some(name) = worklist.pop() {
        if reachable.insert(name.clone()) {
            worklist.extend(leads_to.get(&name).into_iter().flatten().cloned());
        }
    }
    functions.retain(|f| reachable.contains(&f.name));
}
