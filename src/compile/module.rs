use crate::emit::object::{GlobalInfo, ObjectFile};
use crate::ir::function::Function;
use crate::{inline, trace, verify};

use super::{CompileError, CompileOptions, compile, dce, tail_loop};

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
pub(super) fn run_module_passes(functions: &mut Vec<Function>, opts: &CompileOptions) {
    verify_all("ir-construction", functions);

    if opts.enable_tail_loop {
        for func in functions.iter_mut() {
            tail_loop::run_tail_loop(func);
        }
        verify_all("tail-loop", functions);
    }

    inline::inline_module(functions, opts);
    verify_all("inlining", functions);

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
    compile_module_with_globals(functions, opts, vec![], vec![], vec![])
}

/// Compile multiple functions into a single object file, with global variable definitions.
pub fn compile_module_with_globals(
    mut functions: Vec<Function>,
    opts: &CompileOptions,
    globals: Vec<GlobalInfo>,
    rodata: Vec<GlobalInfo>,
    extern_globals: Vec<String>,
) -> Result<ObjectFile, CompileError> {
    run_module_passes(&mut functions, opts);

    let mut module = ObjectFile {
        globals,
        rodata,
        ..Default::default()
    };
    for func in functions {
        module.append(compile(func, opts, None)?);
    }
    module.append(ObjectFile {
        externals: extern_globals,
        ..Default::default()
    });
    Ok(module)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::FunctionBuilder;
    use crate::ir::types::Type;

    fn adder(name: &str, extra: usize) -> Function {
        let mut b = FunctionBuilder::new(name, &[Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let mut acc = p[0];
        // `extra` controls the function's length, which is the whole point of the
        // test below: it is what would shift everything after it.
        for k in 0..=extra {
            let c = b.iconst(k as i64 + 1, Type::I64);
            acc = b.add(acc, c);
        }
        b.ret(Some(acc));
        b.finalize().expect("finalize")
    }

    /// Every function starts on a 16-byte boundary, whatever precedes it.
    ///
    /// This is what makes a statement about where code sits *inside* a function
    /// mean anything: with it, a function's offsets modulo 16 do not depend on the
    /// length of any function before it, so a codegen change in one cannot re-time
    /// the loops of another. Measured without it, growing the first of four
    /// functions moved every absolute address in the last one modulo 16.
    #[test]
    fn function_starts_are_16_byte_aligned() {
        for extra in [0usize, 1, 3, 7] {
            let obj = compile_module(
                vec![adder("first", extra), adder("second", 2), adder("third", 5)],
                &CompileOptions::o1(),
            )
            .expect("module compiles");
            assert_eq!(obj.functions.len(), 3);
            for fi in &obj.functions {
                assert_eq!(
                    fi.offset % 16,
                    0,
                    "function '{}' starts at offset {} with extra={extra}, which is not \
                     16-byte aligned",
                    fi.name,
                    fi.offset,
                );
            }
        }
    }
}
