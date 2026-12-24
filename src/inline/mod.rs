pub mod callgraph;
mod direct;
pub mod remap;
pub mod transform;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use crate::compile::CompileOptions;
use crate::ir::function::Function;

use callgraph::{
    addresses_taken, build_call_graph, count_callers, is_recursive, should_inline,
    topological_order,
};
use direct::{agrees, name_callees};
use transform::inline_call_site;

/// Inline function calls across a module, then eliminate dead functions.
///
/// Dead function elimination needs `opts.whole_program`: a definition nothing
/// here calls may still be the one another object links against. It keeps the functions
/// `in_data` names, whose addresses the module's data holds.
pub fn inline_module(
    functions: &mut Vec<Function>,
    opts: &CompileOptions,
    in_data: &BTreeSet<&str>,
) {
    if !opts.enable_inlining {
        return;
    }

    let mut call_graph = build_call_graph(functions);
    let all_names: Vec<String> = functions.iter().map(|f| f.name.clone()).collect();
    let order = topological_order(&call_graph, &all_names);

    // Build a name->index map for callee lookup.
    let func_names: BTreeMap<String, usize> = functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();

    // Process functions bottom-up: callees before callers.
    for func_name in &order {
        let Some(&caller_idx) = func_names.get(func_name) else {
            continue; // external, not defined
        };

        // Safety cap on inner rescan iterations.
        let max_rescans = opts.max_inline_nodes * 2;
        let mut rescan = 0;

        loop {
            if rescan >= max_rescans {
                break;
            }
            rescan += 1;

            // What was inlined last may be handed the function it is to call.
            let named = name_callees(functions, caller_idx, &func_names);
            call_graph
                .entry(func_name.clone())
                .or_default()
                .extend(named);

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
                        if !agrees(op, callee) || is_recursive(&callee.name, &call_graph) {
                            continue;
                        }
                        let caller_count = count_callers(&callee.name, &call_graph);
                        if should_inline(callee, caller_count, opts) {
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
            inline_call_site(&mut functions[caller_idx], block_idx, op_idx, &callee_clone);
            crate::trace::fired("inline");
        }
    }

    if opts.whole_program {
        eliminate_dead_functions(functions, in_data);
    }
}

/// Removes functions that nothing reachable from "main" calls or takes the address of.
fn eliminate_dead_functions(functions: &mut Vec<Function>, in_data: &BTreeSet<&str>) {
    let mut leads_to = build_call_graph(functions);
    for func in functions.iter() {
        let reached = leads_to.entry(func.name.clone()).or_default();
        reached.extend(addresses_taken(func).into_iter().cloned());
    }
    let func_names: BTreeSet<String> = functions.iter().map(|f| f.name.clone()).collect();

    // The reachability root. Without a definition of it the BFS reaches
    // nothing and every function in the module looks dead.
    if !func_names.contains("main") {
        return;
    }

    // BFS from "main", from what the data can lead to, and from what has a section of its
    // own, which a linker script or the ends of that section can lead to.
    let mut reachable = BTreeSet::new();
    let roots = functions
        .iter()
        .filter(|f| f.placement.section.is_some() || in_data.contains(f.name.as_str()));
    let mut worklist: Vec<_> = roots.map(|f| f.name.clone()).collect();
    worklist.push("main".to_string());

    while let Some(name) = worklist.pop() {
        if !reachable.insert(name.clone()) {
            continue;
        }
        if let Some(callees) = leads_to.get(&name) {
            for callee in callees {
                if !reachable.contains(callee) {
                    worklist.push(callee.clone());
                }
            }
        }
    }

    // Keep functions that are reachable or not defined in this module (externs).
    functions.retain(|f| reachable.contains(&f.name) || !func_names.contains(&f.name));
}
