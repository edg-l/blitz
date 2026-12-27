#![cfg(test)]

use std::collections::{BTreeMap, BTreeSet};

use crate::compile::CompileOptions;
use crate::inline::callgraph::{
    CallFacts, build_call_graph, inline_cost, mutually_recursive, should_inline, topological_order,
};
use crate::inline::inline_module;
use crate::inline::transform::inline_call_site;
use crate::ir::builder::{Arg, FunctionBuilder};
use crate::ir::call_conv::CallConv;
use crate::ir::effectful::{Callee, EffectfulOp};
use crate::ir::function::{Function, Inlining, Linkage};
use crate::ir::op::{Op, PseudoOp, PureOp};
use crate::ir::types::Type;

fn inline_opts() -> CompileOptions {
    CompileOptions {
        enable_inlining: true,
        max_inline_depth: 3,
        max_inline_nodes: 50,
        inline_cost_threshold: 200,
        ..Default::default()
    }
}

/// Build a simple leaf callee: fn leaf() -> i64 { return 42; }
fn build_leaf() -> Function {
    let mut b = FunctionBuilder::new("leaf", &[], &[Type::I64]);
    let c = b.iconst(42, Type::I64);
    b.ret(Some(c));
    b.finalize().expect("leaf finalize")
}

/// Build a void callee: fn void_fn() { return; }
fn build_void() -> Function {
    let mut b = FunctionBuilder::new("void_fn", &[], &[]);
    b.ret(None);
    b.finalize().expect("void finalize")
}

/// Build a callee with stack slots: fn with_slots(x: i64) -> i64 { ... }
fn build_with_slots() -> Function {
    let mut b = FunctionBuilder::new("with_slots", &[Type::I64], &[Type::I64]);
    let slot1 = b.create_stack_slot(8, 8);
    let _slot2 = b.create_stack_slot(16, 8);
    let addr = b.stack_addr(slot1);
    let params = b.params().to_vec();
    b.store(addr, params[0]);
    let loaded = b.load(addr, Type::I64);
    b.ret(Some(loaded));
    b.finalize().expect("with_slots finalize")
}

/// Build a caller that calls leaf(): fn caller() -> i64 { return leaf(); }
fn build_caller_of_leaf() -> Function {
    let mut b = FunctionBuilder::new("main", &[], &[Type::I64]);
    let results = b.call("leaf", &[], &[Type::I64]);
    b.ret(Some(results[0]));
    b.finalize().expect("caller finalize")
}

/// Build a caller that calls void_fn(): fn caller() { void_fn(); return; }
fn build_caller_of_void() -> Function {
    let mut b = FunctionBuilder::new("main", &[], &[]);
    b.call("void_fn", &[], &[]);
    b.ret(None);
    b.finalize().expect("caller finalize")
}

/// Build a caller that calls with_slots(10): fn caller() -> i64 { return with_slots(10); }
fn build_caller_of_slots() -> Function {
    let mut b = FunctionBuilder::new("main", &[], &[Type::I64]);
    let arg = b.iconst(10, Type::I64);
    let results = b.call("with_slots", &[arg], &[Type::I64]);
    b.ret(Some(results[0]));
    b.finalize().expect("caller finalize")
}

// ── Call graph tests ─────────────────────────────────────────────────────

#[test]
fn test_callgraph_build() {
    let caller = build_caller_of_leaf();
    let leaf = build_leaf();
    let void_fn = build_void();

    let functions = vec![caller, leaf, void_fn];
    let graph = build_call_graph(&functions);

    assert!(graph["main"].contains("leaf"));
    assert!(!graph["main"].contains("void_fn"));
    assert!(graph["leaf"].is_empty());
    assert!(graph["void_fn"].is_empty());
}

#[test]
fn test_recursive_detection_direct() {
    // Build a function that calls itself.
    let mut b = FunctionBuilder::new("rec", &[Type::I64], &[Type::I64]);
    let params = b.params().to_vec();
    let results = b.call("rec", &[params[0]], &[Type::I64]);
    b.ret(Some(results[0]));
    let rec_fn = b.finalize().expect("rec finalize");

    let graph = build_call_graph(&[rec_fn]);
    assert!(CallFacts::new(&graph, |_, _| false).is_recursive("rec"));
}

#[test]
fn test_recursive_detection_mutual() {
    // a calls b, b calls a.
    let mut ba = FunctionBuilder::new("a", &[Type::I64], &[Type::I64]);
    let pa = ba.params().to_vec();
    let ra = ba.call("b", &[pa[0]], &[Type::I64]);
    ba.ret(Some(ra[0]));
    let fn_a = ba.finalize().unwrap();

    let mut bb = FunctionBuilder::new("b", &[Type::I64], &[Type::I64]);
    let pb = bb.params().to_vec();
    let rb = bb.call("a", &[pb[0]], &[Type::I64]);
    bb.ret(Some(rb[0]));
    let fn_b = bb.finalize().unwrap();

    let graph = build_call_graph(&[fn_a, fn_b]);
    assert!(CallFacts::new(&graph, |_, _| false).is_recursive("a"));
    assert!(CallFacts::new(&graph, |_, _| false).is_recursive("b"));
}

#[test]
fn mutual_recursion_is_calls_that_lead_back() {
    let name = |i: u32| format!("f{i}");
    for seed in 0..300u32 {
        // A graph of 8 functions, with one to three calls in each that a multiply picks.
        let call = |i: u32, k: u32| (seed * 31 + i * 7 + k * 13).wrapping_mul(2_654_435_761) >> 28;
        let calls = |i: u32| {
            (0..1 + seed % 3)
                .map(move |k| call(i, k))
                .filter(|&to| to < 8)
        };
        let graph: BTreeMap<String, BTreeSet<String>> = (0..8)
            .map(|i| (name(i), calls(i).map(name).collect()))
            .collect();

        let leads_to = |from: &String| {
            let mut reached = graph[from].clone();
            for _ in 0..8 {
                let next: Vec<_> = reached.iter().flat_map(|at| &graph[at]).cloned().collect();
                reached.extend(next);
            }
            reached
        };
        let expected: BTreeSet<BTreeSet<String>> = graph
            .keys()
            .map(|at| {
                let back = |to: &String| to == at || leads_to(to).contains(at);
                let mut group = leads_to(at);
                group.insert(at.clone());
                group.into_iter().filter(back).collect::<BTreeSet<_>>()
            })
            .filter(|group| group.len() > 1)
            .collect();
        let found = mutually_recursive(&graph);
        assert_eq!(found.len(), expected.len(), "seed {seed}");
        assert_eq!(BTreeSet::from_iter(found), expected, "seed {seed}");
    }
}

#[test]
fn test_non_recursive_not_detected() {
    let caller = build_caller_of_leaf();
    let leaf = build_leaf();
    let graph = build_call_graph(&[caller, leaf]);
    assert!(!CallFacts::new(&graph, |_, _| false).is_recursive("main"));
    assert!(!CallFacts::new(&graph, |_, _| false).is_recursive("leaf"));
}

// ── should_inline tests ──────────────────────────────────────────────────

#[test]
fn test_should_inline_simple_leaf() {
    let opts = inline_opts();
    let leaf = build_leaf();
    assert!(should_inline(&leaf, 2, &opts));
}

#[test]
fn test_inline_cost_rejection() {
    let opts = CompileOptions {
        enable_inlining: true,
        max_inline_nodes: 200,
        inline_cost_threshold: 5, // very low threshold
        ..Default::default()
    };
    // build_with_slots has loads/stores which cost 3 each -> cost > 5
    let f = build_with_slots();
    // With multiple callers, cost check applies and rejects
    assert!(!should_inline(&f, 2, &opts));
    // With single caller, always inline (below 4x node cap)
    assert!(should_inline(&f, 1, &opts));
}

#[test]
fn test_inline_no_egraph_skipped() {
    let opts = inline_opts();
    let f = Function::new("no_eg", vec![], vec![Type::I64]);
    assert!(!should_inline(&f, 2, &opts));
}

// ── Inline transform tests ───────────────────────────────────────────────

#[test]
fn test_inline_simple_leaf() {
    let mut caller = build_caller_of_leaf();
    let leaf = build_leaf();

    // Before: caller has a Call op.
    let has_call_before = caller.blocks.iter().any(|b| {
        b.ops
            .iter()
            .any(|op| matches!(op, EffectfulOp::Call { .. }))
    });
    assert!(has_call_before);

    inline_call_site(&mut caller, 0, 0, &leaf);

    // After: no Call ops remain.
    let has_call_after = caller.blocks.iter().any(|b| {
        b.ops
            .iter()
            .any(|op| matches!(op, EffectfulOp::Call { .. }))
    });
    assert!(!has_call_after);

    // The callee's Iconst(42) should have been imported into the caller's egraph.
    let egraph = caller.egraph.as_ref().unwrap();
    let has_42 = egraph.classes.iter().any(|c| {
        c.nodes
            .iter()
            .any(|n| matches!(n.op, Op::Pure(PureOp::Iconst(42, Type::I64))))
    });
    assert!(
        has_42,
        "Iconst(42) should be in caller egraph after inlining"
    );
}

#[test]
fn test_inline_void_callee() {
    let mut caller = build_caller_of_void();
    let void_fn = build_void();

    inline_call_site(&mut caller, 0, 0, &void_fn);

    // No Call ops remain.
    let has_call = caller.blocks.iter().any(|b| {
        b.ops
            .iter()
            .any(|op| matches!(op, EffectfulOp::Call { .. }))
    });
    assert!(!has_call);

    // Find the continuation block. It should have no block params (void return).
    let cont_block = caller.blocks.last().unwrap();
    assert!(
        cont_block.param_types.is_empty(),
        "void callee should produce continuation block with no params"
    );
}

#[test]
fn test_inline_with_stack_slots() {
    let mut caller = build_caller_of_slots();
    let callee = build_with_slots();

    let caller_slots_before = caller.stack_slots.len();
    let callee_slots = callee.stack_slots.len();

    inline_call_site(&mut caller, 0, 0, &callee);

    // Caller should have gained the callee's stack slots.
    assert_eq!(caller.stack_slots.len(), caller_slots_before + callee_slots);

    // Verify StackAddr ops in the egraph have been remapped (offset by caller_slots_before).
    let egraph = caller.egraph.as_ref().unwrap();
    let remapped_stack_addrs: Vec<u32> = egraph
        .classes
        .iter()
        .flat_map(|c| {
            c.nodes.iter().filter_map(|n| {
                if let Op::Pseudo(PseudoOp::StackAddr(slot)) = n.op
                    && slot >= caller_slots_before as u32
                {
                    return Some(slot);
                }
                None
            })
        })
        .collect();
    assert!(
        !remapped_stack_addrs.is_empty(),
        "should have remapped StackAddr ops"
    );
}

#[test]
fn test_inline_recursive_skipped_in_module() {
    let mut b = FunctionBuilder::new("main", &[], &[Type::I64]);
    let r = b.call("rec", &[], &[Type::I64]);
    b.ret(Some(r[0]));
    let main_fn = b.finalize().unwrap();

    let mut br = FunctionBuilder::new("rec", &[], &[Type::I64]);
    let rr = br.call("rec", &[], &[Type::I64]);
    br.ret(Some(rr[0]));
    let rec_fn = br.finalize().unwrap();

    let mut functions = vec![main_fn, rec_fn];
    let opts = inline_opts();
    inline_module(&mut functions, &opts, &BTreeSet::new());

    // rec should not have been inlined into main (it's recursive).
    let main = &functions[0];
    let has_call = main.blocks.iter().any(|b| {
        b.ops
            .iter()
            .any(|op| matches!(op, EffectfulOp::Call { .. }))
    });
    assert!(has_call, "recursive function should not be inlined");
}

// ── Module-level inline + dead function elimination ──────────────────────

#[test]
fn test_inline_module_eliminates_dead() {
    let caller = build_caller_of_leaf();
    let leaf = build_leaf();

    let mut functions = vec![caller, leaf];
    let opts = CompileOptions {
        whole_program: true,
        ..inline_opts()
    };
    inline_module(&mut functions, &opts, &BTreeSet::new());

    // After inlining leaf into main and dead function elimination,
    // leaf should be removed (no remaining call sites).
    let names: Vec<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    assert!(names.contains(&"main"), "main should be kept");
    assert!(!names.contains(&"leaf"), "leaf should be eliminated");
}

/// Another object can call a global function, and none can call a local one.
#[test]
fn a_local_function_goes_when_nothing_leads_to_it() {
    let named = |name: &str, linkage| {
        let mut func = build_leaf();
        func.name = name.into();
        func.linkage = linkage;
        func
    };
    let mut functions = vec![
        build_caller_of_leaf(),
        named("leaf", Linkage::Local),
        named("for_others", Linkage::Global),
        named("in_a_table", Linkage::Local),
    ];
    inline_module(
        &mut functions,
        &inline_opts(),
        &BTreeSet::from(["in_a_table"]),
    );
    let names: Vec<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["main", "for_others", "in_a_table"]);
}

/// A linker script can lead to a function that nothing here calls.
#[test]
fn test_inline_module_keeps_what_has_a_section() {
    let mut leaf = build_leaf();
    leaf.placement.section = Some(".boot".into());
    let mut functions = vec![build_caller_of_leaf(), leaf];
    let opts = CompileOptions {
        whole_program: true,
        ..inline_opts()
    };
    inline_module(&mut functions, &opts, &BTreeSet::new());
    let names: Vec<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["main", "leaf"]);
}

/// The address can go into a table that the processor or a library calls from.
#[test]
fn test_inline_module_keeps_what_has_its_address_taken() {
    let mut b = FunctionBuilder::new("main", &[], &[Type::I64]);
    let address = b.global_addr("leaf");
    b.ret(Some(address));
    let mut functions = vec![b.finalize().unwrap(), build_leaf()];
    let opts = CompileOptions {
        whole_program: true,
        ..inline_opts()
    };
    inline_module(&mut functions, &opts, &BTreeSet::new());
    assert_eq!(functions.len(), 2);
}

/// A global that holds a function's address leads to it as a call does.
#[test]
fn test_inline_module_keeps_what_the_data_names() {
    let mut b = FunctionBuilder::new("main", &[], &[]);
    b.ret(None);
    let mut functions = vec![b.finalize().unwrap(), build_leaf()];
    let opts = CompileOptions {
        whole_program: true,
        ..inline_opts()
    };
    inline_module(&mut functions, &opts, &BTreeSet::from(["leaf"]));
    assert_eq!(functions.len(), 2);
}

#[test]
fn test_inline_module_keeps_called() {
    // Build a scenario where a function is called but not inlinable (too large).
    let caller = build_caller_of_leaf();
    let leaf = build_leaf();

    let mut functions = vec![caller, leaf];
    let opts = CompileOptions {
        enable_inlining: true,
        max_inline_nodes: 0, // too small, nothing gets inlined
        whole_program: true,
        ..Default::default()
    };
    inline_module(&mut functions, &opts, &BTreeSet::new());

    // leaf should still be present since it wasn't inlined.
    let names: Vec<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    assert!(
        names.contains(&"leaf"),
        "called but not inlined function should be kept"
    );
}

// ── New cost/caller-count/topological tests ──────────────────────────────

#[test]
fn test_inline_cost_basic() {
    let leaf = build_leaf();
    let cost = inline_cost(&leaf);
    // leaf has: iconst(42) [cost=0], Ret [cost=0], maybe a few internal nodes
    assert!(cost < 10, "leaf cost should be small, got {cost}");
}

#[test]
fn test_count_callers_single() {
    let caller = build_caller_of_leaf();
    let leaf = build_leaf();
    let graph = build_call_graph(&[caller, leaf]);
    assert_eq!(CallFacts::new(&graph, |_, _| false).caller_count("leaf"), 1);
}

#[test]
fn test_count_callers_multiple() {
    let caller1 = build_caller_of_leaf(); // "main" calls "leaf"
    let leaf = build_leaf();
    // Build a second caller
    let mut b = FunctionBuilder::new("other", &[], &[Type::I64]);
    let r = b.call("leaf", &[], &[Type::I64]);
    b.ret(Some(r[0]));
    let caller2 = b.finalize().unwrap();

    let graph = build_call_graph(&[caller1, caller2, leaf]);
    assert_eq!(CallFacts::new(&graph, |_, _| false).caller_count("leaf"), 2);
}

#[test]
fn test_topological_order_simple() {
    // A calls B, B calls C => order should be [C, B, A]
    let mut ba = FunctionBuilder::new("A", &[], &[Type::I64]);
    let ra = ba.call("B", &[], &[Type::I64]);
    ba.ret(Some(ra[0]));
    let fn_a = ba.finalize().unwrap();

    let mut bb = FunctionBuilder::new("B", &[], &[Type::I64]);
    let rb = bb.call("C", &[], &[Type::I64]);
    bb.ret(Some(rb[0]));
    let fn_b = bb.finalize().unwrap();

    let mut bc = FunctionBuilder::new("C", &[], &[Type::I64]);
    let c = bc.iconst(1, Type::I64);
    bc.ret(Some(c));
    let fn_c = bc.finalize().unwrap();

    let graph = build_call_graph(&[fn_a, fn_b, fn_c]);
    let all = vec!["A".to_string(), "B".to_string(), "C".to_string()];
    let order = topological_order(&graph, &all);

    let pos_a = order.iter().position(|n| n == "A").unwrap();
    let pos_b = order.iter().position(|n| n == "B").unwrap();
    let pos_c = order.iter().position(|n| n == "C").unwrap();
    assert!(pos_c < pos_b, "C should come before B");
    assert!(pos_b < pos_a, "B should come before A");
}

#[test]
fn test_single_caller_always_inlined() {
    let opts = CompileOptions {
        enable_inlining: true,
        max_inline_nodes: 10,     // very small
        inline_cost_threshold: 5, // very low
        ..Default::default()
    };
    let callee = build_with_slots(); // has ~20+ nodes, cost > 5
    // With single caller, should inline (under 4x node cap)
    assert!(should_inline(&callee, 1, &opts));
    // With multiple callers, should NOT inline (exceeds both thresholds)
    assert!(!should_inline(&callee, 2, &opts));
}

#[test]
fn a_hint_makes_room_for_a_larger_body() {
    let mut callee = build_with_slots();
    let opts = CompileOptions {
        enable_inlining: true,
        max_inline_nodes: 200,
        inline_cost_threshold: inline_cost(&callee) - 1,
        ..Default::default()
    };
    assert!(!should_inline(&callee, 2, &opts));
    callee.inlining = Inlining::Hinted;
    assert!(should_inline(&callee, 2, &opts));
    // The hint has a limit of its own.
    let little = CompileOptions {
        inline_cost_threshold: inline_cost(&callee) / 6,
        ..opts
    };
    assert!(!should_inline(&callee, 2, &little));
}

/// A caller of the address of `callee`, which passes one argument of type `arg`.
fn call_of_address(callee: &str, arg: Type, conv: CallConv) -> Function {
    let mut b = FunctionBuilder::new("main", &[], &[Type::I64]);
    let address = b.global_addr(callee);
    let arg = b.iconst(5, arg);
    let results = b.call_value(address, &[Arg::Value(arg)], &[Type::I64], conv, false);
    b.ret(Some(results[0]));
    b.finalize().expect("caller finalize")
}

/// What `main` still calls once the module is inlined.
fn calls_of_main(functions: Vec<Function>) -> Vec<Callee> {
    let mut functions = functions;
    inline_module(&mut functions, &inline_opts(), &BTreeSet::new());
    let main = functions.iter().find(|f| f.name == "main").expect("main");
    main.blocks
        .iter()
        .flat_map(|block| &block.ops)
        .filter_map(|op| match op {
            EffectfulOp::Call { callee, .. } => Some(callee.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_call_of_a_known_address_is_inlined() {
    let main = call_of_address("with_slots", Type::I64, CallConv::SysV);
    assert!(calls_of_main(vec![build_with_slots(), main]).is_empty());
}

#[test]
fn a_call_that_disagrees_with_the_function_stays_a_call_of_the_address() {
    for main in [
        call_of_address("with_slots", Type::I32, CallConv::SysV),
        call_of_address("with_slots", Type::I64, CallConv::Win64),
    ] {
        let calls = calls_of_main(vec![build_with_slots(), main]);
        assert!(matches!(calls[..], [Callee::Value(_)]), "{calls:?}");
    }
}

#[test]
fn a_call_of_an_external_address_is_named() {
    let main = call_of_address("elsewhere", Type::I64, CallConv::SysV);
    let calls = calls_of_main(vec![main]);
    assert!(
        matches!(&calls[..], [Callee::Symbol(name)] if name == "elsewhere"),
        "{calls:?}"
    );
}

/// A variadic function is called with more than it has parameters for, and a function
/// without a prototype can be.
#[test]
fn a_call_that_passes_something_else_is_not_inlined() {
    for args in [0, 2] {
        let mut b = FunctionBuilder::new("main", &[Type::I64], &[Type::I64]);
        let param = b.params()[0];
        let results = b.call("with_slots", &vec![param; args], &[Type::I64]);
        b.ret(Some(results[0]));
        let mut functions = vec![build_with_slots(), b.finalize().expect("main finalize")];
        inline_module(&mut functions, &inline_opts(), &BTreeSet::new());
        let main = &functions[1].blocks;
        let is_call = |op: &EffectfulOp| matches!(op, EffectfulOp::Call { .. });
        assert!(main.iter().flat_map(|block| &block.ops).any(is_call));
    }
}
