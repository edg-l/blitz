use std::collections::BTreeSet;

use crate::emit::object::{GlobalInfo, ObjectFile};
use crate::ir::function::Function;
use crate::{inline, trace, verify};

use super::{
    CompileError, CompileOptions, check_abi, compile, dce, memory_calls, sincos, tail_cycle,
    tail_loop, target,
};

/// Verify every function in the module at a module-level pass boundary.
/// No-op unless `BLITZ_VERIFY` is set.
fn verify_all(stage: &str, functions: &[Function]) {
    if !verify::is_enabled() {
        return;
    }
    for func in functions {
        if let Some(egraph) = func.egraph.as_ref() {
            verify::verify_stage(stage, func, egraph);
        }
    }
}

/// Runs the passes that see every function of the module at once: inlining, what
/// makes more calls inlinable before it, and what it makes removable after.
///
/// `in_data` has the names whose addresses the module's data holds, and `rodata` is its constant
/// data.
pub(super) fn run_module_passes(
    functions: &mut Vec<Function>,
    opts: &CompileOptions,
    in_data: &BTreeSet<&str>,
    rodata: &[GlobalInfo],
) {
    verify_all("ir-construction", functions);
    for func in functions.iter_mut() {
        target::fit(func, opts.cpu);
    }
    verify_all("target", functions);

    if opts.enable_memory_calls {
        memory_calls::expand_memory_calls(functions, rodata);
        verify_all("memory-calls", functions);
    }
    if opts.enable_tail_loop {
        for func in functions.iter_mut() {
            tail_loop::run_tail_loop(func);
        }
        verify_all("tail-loop", functions);
    }
    // Before inlining, which refuses every call of a cycle.
    if opts.enable_tail_cycle && tail_cycle::run_tail_cycle(functions, opts) {
        verify_all("tail-cycle", functions);
    }

    inline::inline_module(functions, opts, in_data);
    verify_all("inlining", functions);
    if opts.enable_memory_calls && opts.enable_inlining {
        memory_calls::expand_memory_calls(functions, rodata);
        verify_all("memory-calls", functions);
    }
    // After inlining, which can bring the two calls together.
    if opts.enable_sincos {
        sincos::join_sin_and_cos(functions);
        verify_all("sincos", functions);
    }

    // DCE1: remove unreachable blocks created by inlining. Unconditional, for
    // the same reason DCE2's CFG half is: an unreachable block is not an
    // optimization opportunity, it is work the rest of the pipeline would do
    // for code that cannot run.
    for func in functions.iter_mut() {
        dce::run_dce1(func);
    }
    verify_all("dce1", functions);

    // A call to a pure function whose results nobody reads computes nothing that
    // can be observed. Module-level because purity is: a function is pure when it
    // stores nothing and calls nothing impure, and `printf` is impure because
    // nothing here can see what it does.
    //
    // Gated with the dead-load half of DCE and for the same reason: removing a
    // call takes away something a debugger could have stepped into, which is the
    // line `-O0` holds. The CFG half of DCE runs at every level; this does not.
    if opts.enable_dce {
        let pure = dce::pure_functions(functions);
        let mut removed = 0;
        for func in functions.iter_mut() {
            let Some(egraph) = func.egraph.take() else {
                continue;
            };
            removed += dce::eliminate_dead_pure_calls(func, &egraph, &pure);
            func.egraph = Some(egraph);
        }
        if removed > 0 && trace::is_enabled("dce") {
            eprintln!("[dce] eliminated {removed} dead call(s) to pure function(s)");
        }
        verify_all("dead-pure-calls", functions);
    }
}

/// Compile multiple functions into a single object file.
///
/// Each `Function` (with its embedded e-graph) is consumed and compiled independently.
pub fn compile_module(
    functions: Vec<Function>,
    opts: &CompileOptions,
) -> Result<ObjectFile, CompileError> {
    compile_module_with_globals(functions, opts, vec![], vec![])
}

/// Compile multiple functions into a single object file, with global variable definitions.
pub fn compile_module_with_globals(
    mut functions: Vec<Function>,
    opts: &CompileOptions,
    globals: Vec<GlobalInfo>,
    rodata: Vec<GlobalInfo>,
) -> Result<ObjectFile, CompileError> {
    // Before a pass inlines a call or removes one.
    functions.iter().try_for_each(check_abi)?;
    let addresses = globals.iter().chain(&rodata).flat_map(|g| &g.addresses);
    let in_data = addresses.map(|address| address.symbol.as_str()).collect();
    run_module_passes(&mut functions, opts, &in_data, &rodata);

    let mut module = ObjectFile {
        globals,
        rodata,
        ..Default::default()
    };
    for func in functions {
        module.append(compile(func, opts, None)?);
    }
    Ok(module)
}
