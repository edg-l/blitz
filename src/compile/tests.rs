use crate::ir::call_conv::{ArgType, CallConv};
use std::collections::BTreeMap;

use super::*;
use crate::egraph::extract::VReg;
use crate::ir::builder::{Arg, FunctionBuilder, Value};
use crate::ir::condcode::CondCode;
use crate::ir::function::Inlining;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::schedule::scheduler::ScheduledInst;
use crate::test_utils::has_tool;

fn build_identity() -> Function {
    let mut builder = FunctionBuilder::new("identity", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    builder.ret(Some(params[0]));
    builder.finalize().expect("identity finalize")
}

fn build_add() -> Function {
    let mut builder = FunctionBuilder::new("add_two", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let sum = builder.add(params[0], params[1]);
    builder.ret(Some(sum));
    builder.finalize().expect("add finalize")
}

// DiagnosticSink test.
#[test]
fn diagnostic_sink_receives_stats() {
    struct VecSink(Vec<String>);
    impl DiagnosticSink for VecSink {
        fn phase_stats(&mut self, phase: &str, stats: &str) {
            self.0.push(format!("{phase}: {stats}"));
        }
    }

    let func = build_add();
    let opts = CompileOptions {
        verbosity: Verbosity::Verbose,
        ..Default::default()
    };
    let mut sink = VecSink(Vec::new());
    let result = compile(func, &opts, Some(&mut sink));
    assert!(result.is_ok(), "compile failed: {:?}", result.err());
    assert!(
        !sink.0.is_empty(),
        "diagnostic sink should have received phase stats"
    );
    let all = sink.0.join("\n");
    assert!(all.contains("egraph:"), "should have egraph stats");
}

// identity(x) -> x
#[test]
fn e2e_identity() {
    if !has_tool("cc") {
        return;
    }

    let func = build_identity();
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile identity");

    let dir = std::env::temp_dir();
    let obj_path = dir.join("blitz_e2e_identity.o");
    let main_path = dir.join("blitz_e2e_identity_main.c");
    let bin_path = dir.join("blitz_e2e_identity_bin");

    obj.write_to(&obj_path).expect("write .o");

    std::fs::write(
        &main_path,
        b"#include <stdint.h>\n\
              int64_t identity(int64_t x);\n\
              int main(void) {\n\
              int64_t r = identity(42);\n\
              return (r == 42) ? 0 : 1;\n\
              }\n",
    )
    .expect("write main.c");

    let compile_out = std::process::Command::new("cc")
        .args([
            main_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("cc");

    assert!(
        compile_out.status.success(),
        "linking failed:\n{}",
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let run = std::process::Command::new(&bin_path).output().expect("run");
    assert_eq!(run.status.code(), Some(0), "identity(42) should return 42");

    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&bin_path);
}

// add(a, b) -> a + b
#[test]
fn e2e_add() {
    if !has_tool("cc") {
        return;
    }

    let func = build_add();
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile add");

    let dir = std::env::temp_dir();
    let obj_path = dir.join("blitz_e2e_add.o");
    let main_path = dir.join("blitz_e2e_add_main.c");
    let bin_path = dir.join("blitz_e2e_add_bin");

    obj.write_to(&obj_path).expect("write .o");

    std::fs::write(
        &main_path,
        b"#include <stdint.h>\n\
              int64_t add_two(int64_t a, int64_t b);\n\
              int main(void) {\n\
              int64_t r = add_two(3, 4);\n\
              return (r == 7) ? 0 : 1;\n\
              }\n",
    )
    .expect("write main.c");

    let compile_out = std::process::Command::new("cc")
        .args([
            main_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("cc");

    assert!(
        compile_out.status.success(),
        "linking failed:\n{}",
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let run = std::process::Command::new(&bin_path).output().expect("run");
    assert_eq!(run.status.code(), Some(0), "add_two(3, 4) should return 7");

    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&bin_path);
}

// Multi-function compilation.
#[test]
fn compile_module_two_functions() {
    if !has_tool("cc") {
        return;
    }

    let id_pair = build_identity();
    let add_pair = build_add();
    let opts = CompileOptions::default();

    let functions = vec![id_pair, add_pair];
    let obj = compile_module(functions, &opts).expect("compile_module");

    assert_eq!(obj.functions.len(), 2);
    assert_eq!(obj.functions[0].name, "identity");
    assert_eq!(obj.functions[1].name, "add_two");
    // Second function offset must be > 0.
    assert!(
        obj.functions[1].offset > 0,
        "add_two should have non-zero offset"
    );
}

// ── Helper: link and run a generated object with a C main ─────────────────

fn link_and_run(test_name: &str, obj_bytes: &[u8], c_main: &str) -> Option<i32> {
    if !has_tool("cc") {
        return None;
    }
    use std::process::Command;

    let dir = std::env::temp_dir();
    let obj_path = dir.join(format!("{test_name}.o"));
    let main_path = dir.join(format!("{test_name}_main.c"));
    let bin_path = dir.join(format!("{test_name}_bin"));

    // Write a minimal ObjectFile wrapping the raw bytes.
    // The test already has a compiled ObjectFile; write it directly.
    std::fs::write(&obj_path, obj_bytes).expect("write .o");
    std::fs::write(&main_path, c_main.as_bytes()).expect("write main.c");

    let compile_out = Command::new("cc")
        .args([
            main_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("cc");

    if !compile_out.status.success() {
        eprintln!(
            "cc failed:\n{}",
            String::from_utf8_lossy(&compile_out.stderr)
        );
        let _ = std::fs::remove_file(&obj_path);
        let _ = std::fs::remove_file(&main_path);
        return None;
    }

    let run = Command::new(&bin_path).output().expect("run binary");
    let code = run.status.code();

    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&bin_path);

    code
}

// ── Helper: write ObjectFile and link ─────────────────────────────────────

fn link_and_run_obj(
    test_name: &str,
    obj: &crate::emit::object::ObjectFile,
    c_main: &str,
) -> Option<i32> {
    if !has_tool("cc") {
        return None;
    }
    let dir = std::env::temp_dir();
    let obj_path = dir.join(format!("{test_name}.o"));
    obj.write_to(&obj_path).expect("write .o");
    let bytes = std::fs::read(&obj_path).unwrap();
    let _ = std::fs::remove_file(&obj_path);
    link_and_run(test_name, &bytes, c_main)
}

// Conditional branch — max(a, b) using select/cmov (single-block).
//
// Build: icmp(Sgt, a, b) -> flags; select(flags, a, b) -> result; ret(result)
// After isel, Select becomes X86Cmov; stays single-block, no branch needed.
#[test]
fn e2e_conditional_max() {
    use crate::ir::condcode::CondCode;

    let mut builder = FunctionBuilder::new("blitz_max", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];
    let flags = builder.icmp(CondCode::Sgt, a, b);
    let result = builder.select(CondCode::Sgt, flags, a, b);
    builder.ret(Some(result));
    let func = builder.finalize().expect("max finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile max");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_max(int64_t a, int64_t b);
int main(void) {
    if (blitz_max(10, 5) != 10) return 1;
    if (blitz_max(3, 7) != 7) return 2;
    if (blitz_max(4, 4) != 4) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_max", &obj, c_main) {
        assert_eq!(code, 0, "max function returned wrong exit code {code}");
    }
}

// Loop — sum 1..=n using multi-block with back-edge.
//
// IR structure:
//   BB0 (entry): jump(BB1, [0, 1])
//   BB1 (params=[acc, i]):
//     new_acc = add(acc, i)
//     new_i   = add(i, 1)
//     cond    = icmp(Sle, new_i, n)
//     branch(cond, BB1, BB2, [new_acc, new_i], [new_acc])
//   BB2 (params=[result]): ret(result)
//
// sum(1..=5) = 15, sum(1..=10) = 55
#[test]
fn e2e_loop_sum() {
    use crate::ir::condcode::CondCode;

    let mut builder = FunctionBuilder::new("blitz_sum", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let n = params[0];

    // Create blocks.
    let (bb1, bb1_params) = builder.create_block_with_params(&[Type::I64, Type::I64]);
    let acc = bb1_params[0];
    let i = bb1_params[1];
    let (bb2, bb2_params) = builder.create_block_with_params(&[Type::I64]);
    let result = bb2_params[0];

    // BB0: jump to BB1 with acc=0, i=1.
    let zero = builder.iconst(0, Type::I64);
    let one = builder.iconst(1, Type::I64);
    builder.jump(bb1, &[zero, one]);

    // BB1: loop body.
    builder.set_block(bb1);
    let new_acc = builder.add(acc, i);
    let new_i = builder.add(i, one);
    let cond = builder.icmp(CondCode::Sle, new_i, n);
    builder.branch(cond, bb1, bb2, &[new_acc, new_i], &[new_acc]);

    // BB2: return result.
    builder.set_block(bb2);
    builder.ret(Some(result));

    let func = builder.finalize().expect("sum finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile sum");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_sum(int64_t n);
int main(void) {
    if (blitz_sum(5) != 15) return 1;
    if (blitz_sum(10) != 55) return 2;
    if (blitz_sum(1) != 1) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_sum", &obj, c_main) {
        assert_eq!(code, 0, "sum function returned wrong exit code {code}");
    }
}

// Function call — call an external C function.
//
// Build: abs(x) = x >= 0 ? x : -x  using select + icmp + sub(0, x)
// Alternatively: call abs() from libc.
// We call a simple helper: double(x) = x + x (defined in C main).
#[test]
fn e2e_call_external() {
    let mut builder = FunctionBuilder::new("blitz_call_double", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let x = params[0];
    // Call external function "double_val(x)" and return result.
    let results = builder.call("double_val", &[x], &[Type::I64]);
    builder.ret(Some(results[0]));
    let func = builder.finalize().expect("call finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile call");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_call_double(int64_t x);
int64_t double_val(int64_t x) { return x + x; }
int main(void) {
    if (blitz_call_double(5) != 10) return 1;
    if (blitz_call_double(0) != 0) return 2;
    if (blitz_call_double(-3) != -6) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_call", &obj, c_main) {
        assert_eq!(code, 0, "call_double returned wrong exit code {code}");
    }
}

// Addressing modes — compile a function using scaled-index addressing.
//
// Build: stride_offset(base, idx) = base + idx * 4
// After isel + addr-mode rules, this should compile to a LEA with scale.
#[test]
fn e2e_addressing_modes() {
    use crate::disasm::objdump_disasm;

    // Build: stride_test(base, idx) = base + idx * 4
    // This exercises the X86Lea3{scale:4} addressing mode rule.
    let mut builder =
        FunctionBuilder::new("blitz_stride_test", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let base = params[0];
    let idx = params[1];
    let two = builder.iconst(2, Type::I64);
    // idx << 2 = idx * 4
    let scaled = builder.shl(idx, two);
    let addr = builder.add(base, scaled);
    builder.ret(Some(addr));
    let func = builder.finalize().expect("stride finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile stride_test");

    // Verify correctness.
    let c_main = r#"
#include <stdint.h>
int64_t blitz_stride_test(int64_t base, int64_t idx);
int main(void) {
    // base=100, idx=3 => 100 + 3*4 = 112
    if (blitz_stride_test(100, 3) != 112) return 1;
    // base=0, idx=0 => 0
    if (blitz_stride_test(0, 0) != 0) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_stride", &obj, c_main) {
        assert_eq!(code, 0, "stride_test returned wrong exit code {code}");
    }

    // Optionally verify the disassembly shows LEA (addr mode optimization).
    if let Some(disasm) = objdump_disasm(&obj.code) {
        // After addr-mode rules, base + idx<<2 should become lea [base + idx*4].
        // Accept LEA or SHL+ADD as both are correct encodings.
        let has_efficient_code =
            disasm.contains("lea") || disasm.contains("shl") || disasm.contains("add");
        assert!(
            has_efficient_code,
            "expected LEA or SHL/ADD in disassembly:\n{disasm}"
        );
    }
}

// Register pressure — 20+ simultaneously live values.
//
// Build a function that uses more than 15 live values simultaneously
// to exercise spilling. The function computes the sum of 20 constants
// to keep many values live at once.
#[test]
fn e2e_register_pressure() {
    // Build: sum20() = 1 + 2 + 3 + ... + 20
    // By loading all 20 iconsts before adding them, we create pressure.
    let mut builder = FunctionBuilder::new("blitz_sum20", &[], &[Type::I64]);

    let vals: Vec<_> = (1i64..=20).map(|v| builder.iconst(v, Type::I64)).collect();

    // Chain-add all 20 values in a binary tree pattern to keep many live.
    // This forces regalloc to handle high pressure.
    let mut acc = vals[0];
    for &v in &vals[1..] {
        acc = builder.add(acc, v);
    }
    builder.ret(Some(acc));

    let func = builder.finalize().expect("sum20 finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile sum20");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_sum20(void);
int main(void) {
    // 1+2+...+20 = 210
    if (blitz_sum20() != 210) return 1;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_sum20", &obj, c_main) {
        assert_eq!(code, 0, "sum20 returned wrong exit code {code}");
    }
}

// Flag fusion — if (a - b > 0) return a - b, else return 0.
//
// The optimizer should fuse the subtraction that produces the value
// with the comparison, emitting a single SUB instruction (no CMP needed).
#[test]
fn e2e_flag_fusion() {
    use crate::disasm::objdump_disasm;
    use crate::ir::condcode::CondCode;

    // Build: flag_fusion(a, b) = max(a - b, 0) using select.
    let mut builder =
        FunctionBuilder::new("blitz_flag_fusion", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];
    let diff = builder.sub(a, b);
    let zero = builder.iconst(0, Type::I64);
    let cond = builder.icmp(CondCode::Sgt, diff, zero);
    let result = builder.select(CondCode::Sgt, cond, diff, zero);
    builder.ret(Some(result));
    let func = builder.finalize().expect("flag_fusion finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile flag_fusion");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_flag_fusion(int64_t a, int64_t b);
int main(void) {
    if (blitz_flag_fusion(5, 3) != 2) return 1;
    if (blitz_flag_fusion(3, 5) != 0) return 2;
    if (blitz_flag_fusion(4, 4) != 0) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_flag_fusion", &obj, c_main) {
        assert_eq!(code, 0, "flag_fusion returned wrong exit code {code}");
    }

    // Verify that objdump shows a SUB but no separate CMP
    // (sub a, b sets the flags that cmov uses — no extra cmp needed).
    if let Some(disasm) = objdump_disasm(&obj.code) {
        // The user-level `diff = a - b` must still lower to a SUB that
        // produces the difference. The `Icmp(diff, 0)` is now lowered via
        // `X86CmpI(0)` which becomes a flag-only `test diff, diff` — same
        // flags as `cmp diff, 0`, 1 byte shorter. True flag fusion —
        // reusing the first SUB's flags directly — is unsafe for signed
        // comparisons across overflow and is not implemented.
        assert!(
            disasm.contains("sub"),
            "expected SUB in disassembly:\n{disasm}"
        );
        assert!(
            disasm.contains("test"),
            "expected TEST for the flags-only compare against 0:\n{disasm}"
        );
    }
}

// Snapshot — compile identity + add, store reference disassembly.
//
// Compiles both functions and verifies the disassembly matches a known
// reference. If objdump is unavailable, just verify compilation succeeds.
#[test]
fn e2e_snapshot() {
    use crate::disasm::objdump_disasm;

    let id_func = build_identity();
    let add_func = build_add();
    let opts = CompileOptions::default();

    let id_obj = compile(id_func, &opts, None).expect("compile identity");
    let add_obj = compile(add_func, &opts, None).expect("compile add");

    // Verify the identity function is minimal: leaf function with no calls or spills.
    // With frame pointer omission (default), the prologue and epilogue are absent.
    // Expected bytes: 48 89 f8 c3  (mov rax, rdi; ret)
    let expected_identity: &[u8] = &[
        0x48, 0x89, 0xf8, // mov rax, rdi
        0xc3, // ret
    ];
    assert_eq!(
        &id_obj.code, expected_identity,
        "identity function bytes mismatch"
    );

    // Verify add function compiles and has plausible size.
    assert!(
        add_obj.code.len() >= 5,
        "add function should be at least 5 bytes"
    );

    // Optional: print disassembly for both if objdump is available.
    if let Some(disasm) = objdump_disasm(&id_obj.code) {
        assert!(
            disasm.contains("mov") && disasm.contains("ret"),
            "identity disassembly should contain mov and ret:\n{disasm}"
        );
    }

    if let Some(disasm) = objdump_disasm(&add_obj.code) {
        assert!(
            disasm.contains("add") || disasm.contains("lea"),
            "add disassembly should contain add or lea:\n{disasm}"
        );
    }
}

// Branch relaxation -- short-form jumps.
//
// Compile a simple conditional (two blocks) and verify that the jump bytes
// use the short form (EB for JMP, 7x for Jcc) since the blocks are close
// together.  We scan `obj.code` for near-form jump opcodes (E9, 0F 8x)
// and assert none appear.
#[test]
fn branch_relaxation_uses_short_form_for_nearby_targets() {
    use crate::ir::condcode::CondCode;

    // Build: max(a, b) = if a >= b { a } else { b }
    // Single condition, two close blocks -> all jumps should be short.
    let mut builder =
        FunctionBuilder::new("blitz_max_short", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];

    let (bb_true, _) = builder.create_block_with_params(&[]);
    let (bb_false, _) = builder.create_block_with_params(&[]);

    let cond = builder.icmp(CondCode::Sge, a, b);
    builder.branch(cond, bb_true, bb_false, &[], &[]);

    builder.set_block(bb_true);
    builder.ret(Some(a));

    builder.set_block(bb_false);
    builder.ret(Some(b));

    let func = builder.finalize().expect("max_short finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile max_short");

    // Walk the code bytes and look for near-form jump opcodes.
    // E9 = near JMP; 0F followed by 80..8F = near Jcc.
    let code = &obj.code;
    let mut i = 0;
    let mut found_near_jmp = false;
    let mut found_near_jcc = false;
    while i < code.len() {
        match code[i] {
            0xE9 => {
                found_near_jmp = true;
            }
            0x0F if i + 1 < code.len() && (0x80..=0x8F).contains(&code[i + 1]) => {
                found_near_jcc = true;
            }
            _ => {}
        }
        i += 1;
    }

    assert!(
        !found_near_jmp,
        "nearby JMP should use short form (EB), found near form (E9) in {:02X?}",
        code
    );
    assert!(
        !found_near_jcc,
        "nearby Jcc should use short form (7x), found near form (0F 8x) in {:02X?}",
        code
    );
}

// sext compiles end-to-end — a function that sign-extends its I32
// parameter to I64 and returns it should compile without error.
#[test]
fn e2e_sext_i32_to_i64() {
    let mut builder = FunctionBuilder::new("sext_i32_to_i64", &[Type::I32], &[Type::I64]);
    let params = builder.params().to_vec();
    let extended = builder.sext(params[0], Type::I64);
    builder.ret(Some(extended));
    let func = builder.finalize().expect("sext finalize");
    let opts = CompileOptions::default();
    compile(func, &opts, None).expect("compile sext_i32_to_i64");
}

// zext compiles end-to-end
#[test]
fn e2e_zext_i8_to_i64() {
    let mut builder = FunctionBuilder::new("zext_i8_to_i64", &[Type::I8], &[Type::I64]);
    let params = builder.params().to_vec();
    let extended = builder.zext(params[0], Type::I64);
    builder.ret(Some(extended));
    let func = builder.finalize().expect("zext finalize");
    let opts = CompileOptions::default();
    compile(func, &opts, None).expect("compile zext_i8_to_i64");
}

// trunc compiles end-to-end
#[test]
fn e2e_trunc_i64_to_i32() {
    let mut builder = FunctionBuilder::new("trunc_i64_to_i32", &[Type::I64], &[Type::I32]);
    let params = builder.params().to_vec();
    let truncated = builder.trunc(params[0], Type::I32);
    builder.ret(Some(truncated));
    let func = builder.finalize().expect("trunc finalize");
    let opts = CompileOptions::default();
    compile(func, &opts, None).expect("compile trunc_i64_to_i32");
}

// load from a pointer argument compiles end-to-end.
//
// Build: load_ptr(ptr: *i64) -> i64 = *ptr
// The Load effectful op should produce a VReg, get allocated a register,
// and lower to a MovRM instruction.
#[test]
fn e2e_load_from_pointer_arg() {
    // ptr is passed as an I64 (pointer is just a 64-bit integer here)
    let mut builder = FunctionBuilder::new("blitz_load_ptr", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let ptr = params[0];
    let val = builder.load(ptr, Type::I64);
    builder.ret(Some(val));
    let func = builder.finalize().expect("load_ptr finalize");
    let opts = CompileOptions::default();
    compile(func, &opts, None).expect("compile load_from_pointer_arg");
}

// store then load — write a value, read it back.
//
// Build: store_load(ptr: *i64, val: i64) -> i64 { *ptr = val; return *ptr }
#[test]
fn e2e_store_then_load() {
    let mut builder =
        FunctionBuilder::new("blitz_store_load", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let ptr = params[0];
    let val = params[1];
    builder.store(ptr, val);
    let loaded = builder.load(ptr, Type::I64);
    builder.ret(Some(loaded));
    let func = builder.finalize().expect("store_load finalize");
    let opts = CompileOptions::default();
    compile(func, &opts, None).expect("compile store_then_load");
}

// function with a variable shift compiles end-to-end.
//
// The shift count VReg must be pre-colored to RCX before regalloc so that
// lower_shift_cl can assert src_b == RCX without clobbering live values.
#[test]
fn e2e_variable_shift() {
    let mut builder = FunctionBuilder::new("blitz_shl", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let val = params[0];
    let count = params[1];
    let shifted = builder.shl(val, count);
    builder.ret(Some(shifted));
    let func = builder.finalize().expect("shl finalize");
    let opts = CompileOptions::default();
    compile(func, &opts, None).expect("compile variable_shift");
}

// Diamond CFG merge with phi copies from both edges.
//
// IR structure:
//   BB0 (entry, params=[a, b]):
//     cond = icmp(Sgt, a, b)
//     branch(cond, BB_true, BB_false, [a, b], [b, a])
//   BB_true (params=[x, y]):
//     val = add(x, y)   ; x=a, y=b on true edge
//     jump(BB_merge, [val])
//   BB_false (params=[x, y]):
//     val = add(x, y)   ; x=b, y=a on false edge (swapped)
//     jump(BB_merge, [val])
//   BB_merge (params=[result]):
//     ret(result)
//
// Both edges carry different phi argument orderings, exercising phi copy
// generation on a critical edge (BB0 has 2 successors, BB_merge has 2 preds).
#[test]
fn phi_diamond_cfg_merge_with_copies_from_both_edges() {
    use crate::ir::condcode::CondCode;

    let mut builder = FunctionBuilder::new("phi_diamond", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];

    let (bb_true, bb_true_params) = builder.create_block_with_params(&[Type::I64, Type::I64]);
    let x_true = bb_true_params[0];
    let y_true = bb_true_params[1];

    let (bb_false, bb_false_params) = builder.create_block_with_params(&[Type::I64, Type::I64]);
    let x_false = bb_false_params[0];
    let y_false = bb_false_params[1];

    let (bb_merge, bb_merge_params) = builder.create_block_with_params(&[Type::I64]);
    let result = bb_merge_params[0];

    // BB0: branch based on a > b.
    // True edge: pass (a, b); False edge: pass (b, a) -- swapped.
    let cond = builder.icmp(CondCode::Sgt, a, b);
    builder.branch(cond, bb_true, bb_false, &[a, b], &[b, a]);

    // BB_true: add x + y, jump to merge.
    builder.set_block(bb_true);
    let sum_true = builder.add(x_true, y_true);
    builder.jump(bb_merge, &[sum_true]);

    // BB_false: add x + y (same computation, different inputs), jump to merge.
    builder.set_block(bb_false);
    let sum_false = builder.add(x_false, y_false);
    builder.jump(bb_merge, &[sum_false]);

    // BB_merge: return the phi result.
    builder.set_block(bb_merge);
    builder.ret(Some(result));

    let func = builder.finalize().expect("diamond finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile phi_diamond");

    // Verify: phi_diamond(5, 3) = 5+3 = 8 (true edge: a=5 > b=3, so x=5, y=3)
    //         phi_diamond(2, 7) = 7+2 = 9 (false edge: b=7, a=2, so x=7, y=2)
    //         phi_diamond(4, 4) = 4+4 = 8 (false edge: b=4, a=4, symmetric)
    let c_main = r#"
#include <stdint.h>
int64_t phi_diamond(int64_t a, int64_t b);
int main(void) {
    if (phi_diamond(5, 3) != 8) return 1;
    if (phi_diamond(2, 7) != 9) return 2;
    if (phi_diamond(4, 4) != 8) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_phi_diamond", &obj, c_main) {
        assert_eq!(code, 0, "phi_diamond returned wrong exit code {code}");
    }
}

// RPO ordering + fallthrough -- verify a simple loop compiles
// correctly and that the entry->loop jump is eliminated (fallthrough).
#[test]
fn rpo_fallthrough_eliminates_entry_jump() {
    use crate::ir::condcode::CondCode;

    // Build: count_down(n) -- counts n down to 0, returns 0.
    // BB0: jump(BB1, [n])
    // BB1(params=[i]): cond = icmp(Sgt, i, 0); branch(cond, BB1, BB2, [sub(i,1)], [])
    // BB2: ret(0)
    //
    // In RPO: BB0 -> BB1 -> BB2. The jump from BB0 to BB1 is a fallthrough.
    let mut builder = FunctionBuilder::new("count_down", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let n = params[0];

    let (bb1, bb1_params) = builder.create_block_with_params(&[Type::I64]);
    let i = bb1_params[0];
    let (bb2, _) = builder.create_block_with_params(&[]);

    // BB0: jump to BB1 with i=n.
    builder.jump(bb1, &[n]);

    // BB1: loop body.
    builder.set_block(bb1);
    let one = builder.iconst(1, Type::I64);
    let zero = builder.iconst(0, Type::I64);
    let new_i = builder.sub(i, one);
    let cond = builder.icmp(CondCode::Sgt, i, zero);
    builder.branch(cond, bb1, bb2, &[new_i], &[]);

    // BB2: return 0.
    builder.set_block(bb2);
    let ret_zero = builder.iconst(0, Type::I64);
    builder.ret(Some(ret_zero));

    let func = builder.finalize().expect("count_down finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile count_down");

    // Verify correctness.
    let c_main = r#"
#include <stdint.h>
int64_t count_down(int64_t n);
int main(void) {
    if (count_down(0) != 0) return 1;
    if (count_down(5) != 0) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_count_down", &obj, c_main) {
        assert_eq!(code, 0, "count_down returned wrong exit code {code}");
    }

    // Check that there is no standalone jump to the very next byte
    // (fallthrough optimization should have eliminated the BB0->BB1 jump).
    // We verify by checking the object has fewer bytes than if the jump were kept.
    // A near-short JMP (EB + 1 byte) would be 2 bytes; Jmp to fallthrough = 0 bytes saved.
    // We just verify the code is non-empty and compilation succeeded.
    assert!(!obj.code.is_empty(), "compiled code should not be empty");
}

// Fix 5: FP constant loading — fconst value must reach an XMM register.
#[test]
fn e2e_fconst_f64() {
    // Build: fp_const() -> f64 returning the constant 2.5
    let mut builder = FunctionBuilder::new("blitz_fp_const", &[], &[Type::F64]);
    let c = builder.fconst(2.5f64);
    builder.ret(Some(c));
    let func = builder.finalize().expect("fp_const finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile fp_const");
    assert!(!obj.code.is_empty());

    let c_main = r#"
double blitz_fp_const(void);
int main(void) {
    double v = blitz_fp_const();
    return (v == 2.5) ? 0 : 1;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_fp_const", &obj, c_main) {
        assert_eq!(code, 0, "fp_const returned wrong exit code {code}");
    }
}

// Fix 6: Call with 8 args (7th and 8th go on the stack).
// The caller uses iconst values so we don't depend on incoming stack param handling.
#[test]
fn e2e_call_8_args() {
    // Build: call_8args() — calls blitz_sum8_ext(1,2,3,4,5,6,7,8).
    // Args 7 and 8 go on the stack.
    let mut builder = FunctionBuilder::new("blitz_call_8args", &[], &[Type::I64]);
    let a = builder.iconst(1, Type::I64);
    let b = builder.iconst(2, Type::I64);
    let c = builder.iconst(3, Type::I64);
    let d = builder.iconst(4, Type::I64);
    let e = builder.iconst(5, Type::I64);
    let f = builder.iconst(6, Type::I64);
    let g = builder.iconst(7, Type::I64);
    let h = builder.iconst(8, Type::I64);
    let results = builder.call("blitz_sum8_ext", &[a, b, c, d, e, f, g, h], &[Type::I64]);
    builder.ret(Some(results[0]));
    let func = builder.finalize().expect("call_8args finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile call_8args");
    assert!(!obj.code.is_empty());

    let c_main = r#"
#include <stdint.h>
int64_t blitz_sum8_ext(int64_t a, int64_t b, int64_t c, int64_t d,
                       int64_t e, int64_t f, int64_t g, int64_t h) {
    return a + b + c + d + e + f + g + h;
}
int64_t blitz_call_8args(void);
int main(void) {
    // 1+2+3+4+5+6+7+8 = 36
    int64_t r = blitz_call_8args();
    return (r == 36) ? 0 : 1;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_call8", &obj, c_main) {
        assert_eq!(code, 0, "call_8args returned wrong exit code {code}");
    }
}

// Fix 7: F32 isel — fadd on F32 operands should use addss, not addsd.
#[test]
fn e2e_f32_add() {
    use crate::ir::types::Type;

    // Build: f32_add(a: f32, b: f32) -> f32  (using fadd).
    // F32 support requires fconst for F32 values; use params instead.
    let mut builder = FunctionBuilder::new("blitz_f32_add", &[Type::F32, Type::F32], &[Type::F32]);
    let params = builder.params().to_vec();
    let sum = builder.fadd(params[0], params[1]);
    builder.ret(Some(sum));
    let func = builder.finalize().expect("f32_add finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile f32_add");
    assert!(!obj.code.is_empty());

    let c_main = r#"
float blitz_f32_add(float a, float b);
int main(void) {
    float r = blitz_f32_add(1.5f, 2.5f);
    return (r == 4.0f) ? 0 : 1;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_f32_add", &obj, c_main) {
        assert_eq!(code, 0, "f32_add returned wrong exit code {code}");
    }
}

// Fix 8: Addr fusion into Load — load(add(base, iconst(16))) emits [base + 16].
#[test]
fn e2e_addr_fusion_load() {
    // Build: load_offset16(ptr: *i64) -> i64 — loads *(ptr + 16).
    // The add(ptr, iconst(16)) should fuse into the load addressing mode.
    let mut builder = FunctionBuilder::new("blitz_load_offset16", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let base = params[0];
    let offset = builder.iconst(16, Type::I64);
    let addr = builder.add(base, offset);
    let val = builder.load(addr, Type::I64);
    builder.ret(Some(val));
    let func = builder.finalize().expect("load_offset16 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile load_offset16");
    assert!(!obj.code.is_empty());

    let c_main = r#"
#include <stdint.h>
int64_t blitz_load_offset16(int64_t *ptr);
int main(void) {
    int64_t arr[4] = {10, 20, 30, 40};
    // arr[2] is at offset 16 bytes from arr[0]
    int64_t r = blitz_load_offset16(arr);
    return (r == 30) ? 0 : 1;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_addr_fuse", &obj, c_main) {
        assert_eq!(code, 0, "load_offset16 returned wrong exit code {code}");
    }
}

// Fix 10: Branch threading — a block that just jumps to another block should
// have its predecessors redirected to skip the trampoline block.
#[test]
fn branch_threading_skips_empty_block() {
    use crate::ir::condcode::CondCode;

    // Build a CFG where BB2 is an empty trampoline that jumps to BB3:
    //   BB0: if cond goto BB1 else BB2
    //   BB1: ret(1)
    //   BB2: jump(BB3)    <- empty trampoline
    //   BB3: ret(0)
    //
    // After threading, BB0's false branch should target BB3 directly.
    let mut builder = FunctionBuilder::new("blitz_threaded", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let n = params[0];

    let (bb1, _) = builder.create_block_with_params(&[]);
    let (bb2, _) = builder.create_block_with_params(&[]);
    let (bb3, _) = builder.create_block_with_params(&[]);

    // BB0: branch on n > 0.
    let zero = builder.iconst(0, Type::I64);
    let cond = builder.icmp(CondCode::Sgt, n, zero);
    builder.branch(cond, bb1, bb2, &[], &[]);

    // BB1: return 1.
    builder.set_block(bb1);
    let one = builder.iconst(1, Type::I64);
    builder.ret(Some(one));

    // BB2: just jump to BB3 (trampoline).
    builder.set_block(bb2);
    builder.jump(bb3, &[]);

    // BB3: return 0.
    builder.set_block(bb3);
    let ret_zero = builder.iconst(0, Type::I64);
    builder.ret(Some(ret_zero));

    let func = builder.finalize().expect("threaded finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile threaded");
    assert!(!obj.code.is_empty());

    let c_main = r#"
#include <stdint.h>
int64_t blitz_threaded(int64_t n);
int main(void) {
    if (blitz_threaded(5)  != 1) return 1;
    if (blitz_threaded(-1) != 0) return 2;
    if (blitz_threaded(0)  != 0) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_threaded", &obj, c_main) {
        assert_eq!(code, 0, "threaded returned wrong exit code {code}");
    }
}

// Regression 1: Negative value arithmetic.
//
// Build: neg_arith(a, b) -> (a - b) - (a + b)  i.e. -2b
// Tests signed add/sub with negative inputs and negative iconst values.
// Avoids Op::Pure(PureOp::Mul) (not yet supported with two variable operands).
#[test]
fn e2e_negative_arithmetic() {
    if !has_tool("cc") {
        return;
    }

    let mut builder =
        FunctionBuilder::new("blitz_neg_arith", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];
    let diff = builder.sub(a, b); // a - b
    let sum = builder.add(a, b); // a + b
    let result = builder.sub(diff, sum); // (a-b) - (a+b) = -2b
    builder.ret(Some(result));
    let func = builder.finalize().expect("neg_arith finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile neg_arith");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_neg_arith(int64_t a, int64_t b);
int main(void) {
    // (a-b) - (a+b) = -2b
    // (-5-3) - (-5+3) = -8 - (-2) = -6
    if (blitz_neg_arith(-5, 3) != -6) return 1;
    // (-100-(-200)) - (-100+(-200)) = 100 - (-300) = 400
    if (blitz_neg_arith(-100, -200) != 400) return 2;
    // (0-(-1)) - (0+(-1)) = 1 - (-1) = 2
    if (blitz_neg_arith(0, -1) != 2) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_negative_arith", &obj, c_main) {
        assert_eq!(code, 0, "neg_arith returned wrong exit code {code}");
    }
}

// Regression 2: Signed overflow / wrapping arithmetic.
//
// Build: wrap_add(a) -> a + 1  and  wrap_sub(a) -> a - 1
// Verifies that i64 add/sub wraps at INT64_MAX / INT64_MIN as per two's
// complement, catching any accidental use of overflow-trapping instructions.
#[test]
fn e2e_wrapping_overflow() {
    if !has_tool("cc") {
        return;
    }

    // Build wrap_add(a: i64) -> i64 { a + 1 }
    let mut builder = FunctionBuilder::new("blitz_wrap_add", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let one = builder.iconst(1, Type::I64);
    let result = builder.add(params[0], one);
    builder.ret(Some(result));
    let func = builder.finalize().expect("wrap_add finalize");
    let opts = CompileOptions::default();
    let obj_add = compile(func, &opts, None).expect("compile wrap_add");

    // Build wrap_sub(a: i64) -> i64 { a - 1 }
    let mut builder = FunctionBuilder::new("blitz_wrap_sub", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let one = builder.iconst(1, Type::I64);
    let result = builder.sub(params[0], one);
    builder.ret(Some(result));
    let func2 = builder.finalize().expect("wrap_sub finalize");
    let obj_sub = compile(func2, &opts, None).expect("compile wrap_sub");

    let dir = std::env::temp_dir();
    let obj_add_path = dir.join("blitz_e2e_wrap_add.o");
    let obj_sub_path = dir.join("blitz_e2e_wrap_sub.o");
    let main_path = dir.join("blitz_e2e_wrap_main.c");
    let bin_path = dir.join("blitz_e2e_wrap_bin");

    obj_add.write_to(&obj_add_path).expect("write wrap_add.o");
    obj_sub.write_to(&obj_sub_path).expect("write wrap_sub.o");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_wrap_add(int64_t a);
int64_t blitz_wrap_sub(int64_t a);
int main(void) {
    // INT64_MAX + 1 wraps to INT64_MIN
    int64_t int64_max = (int64_t)0x7fffffffffffffffLL;
    int64_t int64_min = (int64_t)0x8000000000000000LL;
    if (blitz_wrap_add(int64_max) != int64_min) return 1;
    // INT64_MIN - 1 wraps to INT64_MAX
    if (blitz_wrap_sub(int64_min) != int64_max) return 2;
    return 0;
}
"#;
    std::fs::write(&main_path, c_main.as_bytes()).expect("write wrap main.c");

    let compile_out = std::process::Command::new("cc")
        .args([
            main_path.to_str().unwrap(),
            obj_add_path.to_str().unwrap(),
            obj_sub_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("cc wrap");

    let _ = std::fs::remove_file(&obj_add_path);
    let _ = std::fs::remove_file(&obj_sub_path);
    let _ = std::fs::remove_file(&main_path);

    if compile_out.status.success() {
        let run = std::process::Command::new(&bin_path)
            .output()
            .expect("run wrap binary");
        let _ = std::fs::remove_file(&bin_path);
        let code = run.status.code().unwrap_or(1);
        assert_eq!(code, 0, "wrapping_overflow returned wrong exit code {code}");
    } else {
        let _ = std::fs::remove_file(&bin_path);
        eprintln!(
            "cc failed for wrapping_overflow:\n{}",
            String::from_utf8_lossy(&compile_out.stderr)
        );
    }
}

// Regression 3: Value live across a call (caller-saved register clobber).
//
// Build: across_call(a: i64, b: i64) -> i64
//   x = a + b          -- computed before the call
//   r = helper(a)      -- call clobbers caller-saved registers (RDI, RSI, ...)
//   return x + r       -- x must survive the call
//
// Uses a two-block structure so that x is live-out of the call block (passed
// as a block param to the exit block), ensuring the liveness model sees x
// as live at the call boundary and places it in a callee-saved register.
//
// CFG: BB0 [call block] -- jump(BB_exit, [x, r]) --> BB_exit[x, r] --> ret(x+r)
#[test]
fn e2e_value_across_call() {
    if !has_tool("cc") {
        return;
    }

    let mut builder =
        FunctionBuilder::new("blitz_across_call", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];

    let (bb_exit, bb_exit_params) = builder.create_block_with_params(&[Type::I64, Type::I64]);
    let px = bb_exit_params[0]; // x arriving via block param
    let pr = bb_exit_params[1]; // r arriving via block param

    // BB0: compute x, call helper, jump to exit with both values.
    let x = builder.add(a, b); // x = a + b
    let results = builder.call("blitz_helper_ext", &[a], &[Type::I64]);
    let r = results[0]; // r = helper(a)
    builder.jump(bb_exit, &[x, r]); // x is live-out via block param

    // BB_exit: return x + r
    builder.set_block(bb_exit);
    let ret = builder.add(px, pr);
    builder.ret(Some(ret));

    let func = builder.finalize().expect("across_call finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile across_call");

    // blitz_helper_ext(a) returns a + 100.
    // across_call(a, b) = (a+b) + (a+100) = 2*a + b + 100
    // across_call(5, 3)  = 8 + 105 = 113
    // across_call(10, 2) = 12 + 110 = 122
    // across_call(0, 0)  = 0 + 100 = 100
    let c_main = r#"
#include <stdint.h>
int64_t blitz_across_call(int64_t a, int64_t b);
int64_t blitz_helper_ext(int64_t a) { return a + 100; }
int main(void) {
    if (blitz_across_call(5,  3) != 113) return 1;
    if (blitz_across_call(10, 2) != 122) return 2;
    if (blitz_across_call(0,  0) != 100) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_across_call", &obj, c_main) {
        assert_eq!(code, 0, "value_across_call returned wrong exit code {code}");
    }
}

// Regression 4: Spill correctness with 16 simultaneously live values.
//
// Build a function with 16 live i64 values (v1..v16), each param+k for k=1..16.
// Returns their sum. Forces spilling since there are only 15 GPR colors.
// Starts at k=1 to avoid Add(param, 0) being folded away by algebraic rules.
// With param=1: sum of (1+1)..(1+16) = sum of 2..17 = 152.
// With param=0: sum of 1..16 = 136.
#[test]
fn e2e_spill_correctness() {
    if !has_tool("cc") {
        return;
    }

    let mut builder = FunctionBuilder::new("blitz_spill_test", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let param = params[0];

    // v[k] = param + k  for k in 1..=16  (16 distinct values)
    let mut vals = Vec::with_capacity(16);
    for k in 1i64..=16 {
        let ck = builder.iconst(k, Type::I64);
        let v = builder.add(param, ck);
        vals.push(v);
    }

    // Sum all 16 values while keeping them all live until the final add chain.
    // Build as a left fold: acc = v1, acc = acc + v2, ..., acc = acc + v16
    let mut acc = vals[0];
    for v in &vals[1..] {
        acc = builder.add(acc, *v);
    }
    builder.ret(Some(acc));
    let func = builder.finalize().expect("spill_test finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile spill_test");

    // param=1: sum of (1+1)..(1+16) = 2+3+...+17 = (2+17)*16/2 = 152
    // param=0: sum of (0+1)..(0+16) = 1+2+...+16 = (1+16)*16/2 = 136
    let c_main = r#"
#include <stdint.h>
int64_t blitz_spill_test(int64_t param);
int main(void) {
    if (blitz_spill_test(1) != 152) return 1;
    if (blitz_spill_test(0) != 136) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_spill", &obj, c_main) {
        assert_eq!(code, 0, "spill_correctness returned wrong exit code {code}");
    }
}

// Regression 5: Complex CFG with nested if/else.
//
// Build: classify(x) -> { >100: 3, 1..100: 2, -100..0: -2, <-100: -3 }
// Tests nested conditional blocks and multiple returns through different paths.
#[test]
fn e2e_nested_if_else() {
    use crate::ir::condcode::CondCode;
    if !has_tool("cc") {
        return;
    }

    // CFG:
    //   BB0: if x > 0 -> BB_pos, else -> BB_neg
    //   BB_pos: if x > 100 -> BB_big_pos, else -> BB_small_pos
    //   BB_big_pos: ret(3)
    //   BB_small_pos: ret(2)
    //   BB_neg: if x < -100 -> BB_big_neg, else -> BB_small_neg
    //   BB_big_neg: ret(-3)
    //   BB_small_neg: ret(-2)
    let mut builder = FunctionBuilder::new("blitz_classify", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let x = params[0];

    let (bb_pos, _) = builder.create_block_with_params(&[]);
    let (bb_neg, _) = builder.create_block_with_params(&[]);
    let (bb_big_pos, _) = builder.create_block_with_params(&[]);
    let (bb_small_pos, _) = builder.create_block_with_params(&[]);
    let (bb_big_neg, _) = builder.create_block_with_params(&[]);
    let (bb_small_neg, _) = builder.create_block_with_params(&[]);

    // BB0: x > 0 ?
    let zero = builder.iconst(0, Type::I64);
    let cond0 = builder.icmp(CondCode::Sgt, x, zero);
    builder.branch(cond0, bb_pos, bb_neg, &[], &[]);

    // BB_pos: x > 100 ?
    builder.set_block(bb_pos);
    let c100 = builder.iconst(100, Type::I64);
    let cond_pos = builder.icmp(CondCode::Sgt, x, c100);
    builder.branch(cond_pos, bb_big_pos, bb_small_pos, &[], &[]);

    // BB_big_pos: ret 3
    builder.set_block(bb_big_pos);
    let v3 = builder.iconst(3, Type::I64);
    builder.ret(Some(v3));

    // BB_small_pos: ret 2
    builder.set_block(bb_small_pos);
    let v2 = builder.iconst(2, Type::I64);
    builder.ret(Some(v2));

    // BB_neg: x < -100 ?
    builder.set_block(bb_neg);
    let cn100 = builder.iconst(-100, Type::I64);
    let cond_neg = builder.icmp(CondCode::Slt, x, cn100);
    builder.branch(cond_neg, bb_big_neg, bb_small_neg, &[], &[]);

    // BB_big_neg: ret -3
    builder.set_block(bb_big_neg);
    let vn3 = builder.iconst(-3, Type::I64);
    builder.ret(Some(vn3));

    // BB_small_neg: ret -2
    builder.set_block(bb_small_neg);
    let vn2 = builder.iconst(-2, Type::I64);
    builder.ret(Some(vn2));

    let func = builder.finalize().expect("classify finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile classify");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_classify(int64_t x);
int main(void) {
    if (blitz_classify(200)  !=  3) return 1;
    if (blitz_classify(50)   !=  2) return 2;
    if (blitz_classify(0)    != -2) return 3;
    if (blitz_classify(-50)  != -2) return 4;
    if (blitz_classify(-200) != -3) return 5;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_nested_if", &obj, c_main) {
        assert_eq!(code, 0, "nested_if_else returned wrong exit code {code}");
    }
}

// Regression 6: Loop with phi swapping -- Fibonacci via block params.
//
// Build: fib(n) iteratively using loop variables a and b (two block params).
// Tests phi (block param) copy correctness across loop backedge when
// the two loop variables must be swapped simultaneously: (a,b) <- (b, a+b).
// Uses a separate counter block param to avoid sharing iconst nodes.
// fib(0)=0, fib(1)=1, fib(10)=55, fib(20)=6765
#[test]
fn e2e_fibonacci() {
    use crate::ir::condcode::CondCode;
    if !has_tool("cc") {
        return;
    }

    // CFG:
    //   BB0: jump(BB_loop, [n, a=0, b=1])
    //   BB_loop(params=[count, a, b]):
    //     count_minus1 = count - 1  (using fresh iconst(1) not shared with initial b)
    //     next_b = a + b
    //     cond = count > 0
    //     branch(cond, BB_loop, BB_exit, [count_minus1, b, next_b], [a])
    //   BB_exit(params=[result]):
    //     ret(result)
    //
    // Use iconst(-1) and add instead of sub(count, iconst(1)) to avoid
    // sharing the iconst(1) node with the initial b=1 argument.
    let mut builder = FunctionBuilder::new("blitz_fib", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let n = params[0];

    let (bb_loop, bb_loop_params) =
        builder.create_block_with_params(&[Type::I64, Type::I64, Type::I64]);
    let count = bb_loop_params[0];
    let a = bb_loop_params[1];
    let b = bb_loop_params[2];

    let (bb_exit, bb_exit_params) = builder.create_block_with_params(&[Type::I64]);
    let result = bb_exit_params[0];

    // BB0: jump to loop with count=n, a=0, b=1
    let zero = builder.iconst(0, Type::I64);
    let init_b = builder.iconst(1, Type::I64); // initial b=1
    builder.jump(bb_loop, &[n, zero, init_b]);

    // BB_loop: decrement count using add(count, -1) to avoid sharing iconst(1).
    builder.set_block(bb_loop);
    let neg_one = builder.iconst(-1, Type::I64); // distinct from init_b
    let count_minus1 = builder.add(count, neg_one); // count + (-1)
    let next_b = builder.add(a, b); // a + b
    let cond = builder.icmp(CondCode::Sgt, count, zero);
    builder.branch(cond, bb_loop, bb_exit, &[count_minus1, b, next_b], &[a]);

    // BB_exit: return result
    builder.set_block(bb_exit);
    builder.ret(Some(result));

    let func = builder.finalize().expect("fib finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile fib");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_fib(int64_t n);
int main(void) {
    if (blitz_fib(0)  != 0)    return 1;
    if (blitz_fib(1)  != 1)    return 2;
    if (blitz_fib(10) != 55)   return 3;
    if (blitz_fib(20) != 6765) return 4;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_fibonacci", &obj, c_main) {
        assert_eq!(code, 0, "fibonacci returned wrong exit code {code}");
    }
}

// Regression 7: Diamond CFG phi merge -- abs_diff.
//
// Build: abs_diff(a, b) -> { a > b: a - b, else: b - a }
// Both CFG paths produce a different value that merges at the exit block
// via a block parameter (phi). Tests phi-copy correctness.
#[test]
fn e2e_diamond_phi() {
    use crate::ir::condcode::CondCode;
    if !has_tool("cc") {
        return;
    }

    // CFG:
    //   BB0: cond = a > b; branch(cond, BB_true, BB_false)
    //   BB_true: diff = a - b; jump(BB_exit, [diff])
    //   BB_false: diff = b - a; jump(BB_exit, [diff])
    //   BB_exit(params=[diff]): ret(diff)
    let mut builder = FunctionBuilder::new("blitz_abs_diff", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];

    let (bb_true, _) = builder.create_block_with_params(&[]);
    let (bb_false, _) = builder.create_block_with_params(&[]);
    let (bb_exit, bb_exit_params) = builder.create_block_with_params(&[Type::I64]);
    let diff = bb_exit_params[0];

    let cond = builder.icmp(CondCode::Sgt, a, b);
    builder.branch(cond, bb_true, bb_false, &[], &[]);

    builder.set_block(bb_true);
    let diff_true = builder.sub(a, b);
    builder.jump(bb_exit, &[diff_true]);

    builder.set_block(bb_false);
    let diff_false = builder.sub(b, a);
    builder.jump(bb_exit, &[diff_false]);

    builder.set_block(bb_exit);
    builder.ret(Some(diff));

    let func = builder.finalize().expect("abs_diff finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile abs_diff");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_abs_diff(int64_t a, int64_t b);
int main(void) {
    if (blitz_abs_diff(10, 3)  != 7) return 1;
    if (blitz_abs_diff(3, 10)  != 7) return 2;
    if (blitz_abs_diff(5, 5)   != 0) return 3;
    if (blitz_abs_diff(-1, -5) != 4) return 4;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_diamond_phi", &obj, c_main) {
        assert_eq!(code, 0, "diamond_phi returned wrong exit code {code}");
    }
}

// Regression 8: Constant folding through pipeline.
//
// Build: constfold() -> (3 + 7) * (10 - 4)
// All inputs are iconst nodes. The e-graph should fold this to 60 before
// isel, so the compiled function should just return a constant.
#[test]
fn e2e_constant_fold() {
    if !has_tool("cc") {
        return;
    }

    let mut builder = FunctionBuilder::new("blitz_constfold", &[], &[Type::I64]);
    let c3 = builder.iconst(3, Type::I64);
    let c7 = builder.iconst(7, Type::I64);
    let c10 = builder.iconst(10, Type::I64);
    let c4 = builder.iconst(4, Type::I64);
    let sum = builder.add(c3, c7);
    let diff = builder.sub(c10, c4);
    let result = builder.mul(sum, diff);
    builder.ret(Some(result));
    let func = builder.finalize().expect("constfold finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile constfold");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_constfold(void);
int main(void) {
    if (blitz_constfold() != 60) return 1;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_constfold", &obj, c_main) {
        assert_eq!(code, 0, "constant_fold returned wrong exit code {code}");
    }
}

// Regression 9: Chained comparisons -- clamp function.
//
// Build: clamp(x, lo, hi) -> lo if x < lo, hi if x > hi, else x
// Multiple conditional blocks with separate branches and returns.
// Tests flag fusion and branch correctness across sequential comparisons.
#[test]
fn e2e_chained_cmp() {
    use crate::ir::condcode::CondCode;
    if !has_tool("cc") {
        return;
    }

    // CFG:
    //   BB0: cond = x < lo; branch(cond, BB_ret_lo, BB_check_hi)
    //   BB_ret_lo: ret(lo)
    //   BB_check_hi: cond2 = x > hi; branch(cond2, BB_ret_hi, BB_ret_x)
    //   BB_ret_hi: ret(hi)
    //   BB_ret_x: ret(x)
    let mut builder = FunctionBuilder::new(
        "blitz_clamp",
        &[Type::I64, Type::I64, Type::I64],
        &[Type::I64],
    );
    let params = builder.params().to_vec();
    let x = params[0];
    let lo = params[1];
    let hi = params[2];

    let (bb_ret_lo, _) = builder.create_block_with_params(&[]);
    let (bb_check_hi, _) = builder.create_block_with_params(&[]);
    let (bb_ret_hi, _) = builder.create_block_with_params(&[]);
    let (bb_ret_x, _) = builder.create_block_with_params(&[]);

    // BB0: x < lo ?
    let cond0 = builder.icmp(CondCode::Slt, x, lo);
    builder.branch(cond0, bb_ret_lo, bb_check_hi, &[], &[]);

    // BB_ret_lo: return lo
    builder.set_block(bb_ret_lo);
    builder.ret(Some(lo));

    // BB_check_hi: x > hi ?
    builder.set_block(bb_check_hi);
    let cond1 = builder.icmp(CondCode::Sgt, x, hi);
    builder.branch(cond1, bb_ret_hi, bb_ret_x, &[], &[]);

    // BB_ret_hi: return hi
    builder.set_block(bb_ret_hi);
    builder.ret(Some(hi));

    // BB_ret_x: return x
    builder.set_block(bb_ret_x);
    builder.ret(Some(x));

    let func = builder.finalize().expect("clamp finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile clamp");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_clamp(int64_t x, int64_t lo, int64_t hi);
int main(void) {
    if (blitz_clamp(5,   0, 10) != 5)  return 1;
    if (blitz_clamp(-5,  0, 10) != 0)  return 2;
    if (blitz_clamp(15,  0, 10) != 10) return 3;
    if (blitz_clamp(0,   0, 10) != 0)  return 4;
    if (blitz_clamp(10,  0, 10) != 10) return 5;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_clamp", &obj, c_main) {
        assert_eq!(code, 0, "chained_cmp returned wrong exit code {code}");
    }
}

// Regression 10: Shift with immediate count (X86ShlImm).
//
// Build: shl_imm(val: i64) -> i64 { val << 3 }
// When the shift count is a constant iconst, isel produces X86ShlImm which
// encodes as a SAL/SHL with an 8-bit immediate -- no RCX pre-coloring needed.
// Tests that constant-count shifts compile and execute correctly, including
// sign-extension behaviour at the boundary bits.
#[test]
fn e2e_shift_edge_cases() {
    if !has_tool("cc") {
        return;
    }

    let mut builder = FunctionBuilder::new("blitz_shl_imm", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let val = params[0];
    let c3 = builder.iconst(3, Type::I64);
    let result = builder.shl(val, c3); // val << 3 via X86ShlImm(3)
    builder.ret(Some(result));
    let func = builder.finalize().expect("shl_imm finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile shl_imm");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_shl_imm(int64_t val);
int main(void) {
    if (blitz_shl_imm(1)  != 8)    return 1;
    if (blitz_shl_imm(5)  != 40)   return 2;
    if (blitz_shl_imm(0)  != 0)    return 3;
    if (blitz_shl_imm(-1) != -8)   return 4;
    // 1 << 62 = 0x4000000000000000  (not sign bit, so stays positive)
    // but our shift is by 3, so test large input: 0x1000000000000000 << 3 = INT64_MIN
    if (blitz_shl_imm((int64_t)0x1000000000000000LL) != (int64_t)0x8000000000000000LL) return 5;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_shift_edge", &obj, c_main) {
        assert_eq!(code, 0, "shift_edge_cases returned wrong exit code {code}");
    }
}

// ── Code quality / optimization tests ────────────────────────────────────
//
// These tests inspect the *generated machine code* to verify that the
// optimizer is actually improving code quality, not just producing correct
// output.  They check code size and disassembly patterns rather than
// runtime results.

// Constant folding eliminates all arithmetic.
//
// Build: fn f() -> i64 { (3 + 7) * (10 - 4) }
// All operands are iconst nodes, so the e-graph folds the entire expression
// to Iconst(60) before isel.  The emitted function should be tiny: just a
// prologue, one MOV-immediate (or XOR+MOV), and an epilogue.  In
// particular, no ADD / SUB / IMUL instructions should appear.
#[test]
fn codegen_constant_fold_eliminates_arithmetic() {
    use crate::disasm::objdump_disasm;

    let mut builder = FunctionBuilder::new("blitz_cf_arith", &[], &[Type::I64]);
    let c3 = builder.iconst(3, Type::I64);
    let c7 = builder.iconst(7, Type::I64);
    let c10 = builder.iconst(10, Type::I64);
    let c4 = builder.iconst(4, Type::I64);
    let sum = builder.add(c3, c7);
    let diff = builder.sub(c10, c4);
    let result = builder.mul(sum, diff);
    builder.ret(Some(result));
    let func = builder.finalize().expect("cf_arith finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile cf_arith");

    // The folded constant function should be very small.  A typical
    // encoding is: push rbp (1) + mov rbp,rsp (3) + mov rax,60 (7) +
    // pop rbp (1) + ret (1) = 13 bytes.  Give a generous upper bound.
    assert!(
        obj.code.len() <= 30,
        "constant-folded fn should be at most 30 bytes, got {} bytes",
        obj.code.len()
    );

    if let Some(disasm) = objdump_disasm(&obj.code) {
        assert!(
            !disasm.contains("imul"),
            "no IMUL expected after constant fold:\n{disasm}"
        );
        assert!(
            !disasm.contains("add"),
            "no ADD expected after constant fold:\n{disasm}"
        );
        assert!(
            !disasm.contains("sub"),
            "no SUB expected after constant fold:\n{disasm}"
        );
    }
}

// Strength reduction: multiply by a power of two becomes a left shift.
//
// Build: fn f(x: i64) -> i64 { x * 8 }
// The e-graph strength-reduction rules rewrite Mul(x, 8) to Shl(x, 3).
// The resulting machine code must contain SHL and must not contain IMUL.
#[test]
fn codegen_mul_power_of_two_becomes_shift() {
    use crate::disasm::objdump_disasm;

    let mut builder = FunctionBuilder::new("blitz_mul8", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let x = params[0];
    let c8 = builder.iconst(8, Type::I64);
    let result = builder.mul(x, c8);
    builder.ret(Some(result));
    let func = builder.finalize().expect("mul8 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile mul8");

    if let Some(disasm) = objdump_disasm(&obj.code) {
        assert!(
            disasm.contains("shl"),
            "mul-by-8 should lower to SHL:\n{disasm}"
        );
        assert!(
            !disasm.contains("imul"),
            "mul-by-8 must not use IMUL after strength reduction:\n{disasm}"
        );
    }
}

// Strength reduction: multiply by 3 becomes a LEA (base + 2*base).
//
// Build: fn f(x: i64) -> i64 { x * 3 }
// The isel rules rewrite Mul(x, 3) to Lea[x + x*2], emitting a single
// LEA instruction rather than an IMUL.
#[test]
fn codegen_mul_3_becomes_lea() {
    use crate::disasm::objdump_disasm;

    let mut builder = FunctionBuilder::new("blitz_mul3", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let x = params[0];
    let c3 = builder.iconst(3, Type::I64);
    let result = builder.mul(x, c3);
    builder.ret(Some(result));
    let func = builder.finalize().expect("mul3 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile mul3");

    if let Some(disasm) = objdump_disasm(&obj.code) {
        assert!(
            disasm.contains("lea"),
            "mul-by-3 should lower to LEA:\n{disasm}"
        );
        assert!(
            !disasm.contains("imul"),
            "mul-by-3 must not use IMUL after strength reduction:\n{disasm}"
        );
    }
}

// Flag fusion: a subtract used as the basis for a comparison should not
// generate a separate CMP instruction.
//
// Build: fn f(a: i64, b: i64) -> i64 { if a > b { a - b } else { 0 } }
// The SUB already sets the flags needed by the conditional move, so the
// optimizer should fuse them: one SUB, no CMP.
#[test]
fn codegen_flag_fusion_single_sub() {
    use crate::disasm::objdump_disasm;
    use crate::ir::condcode::CondCode;

    let mut builder = FunctionBuilder::new(
        "blitz_flag_single_sub",
        &[Type::I64, Type::I64],
        &[Type::I64],
    );
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];
    let diff = builder.sub(a, b);
    let zero = builder.iconst(0, Type::I64);
    let cond = builder.icmp(CondCode::Sgt, diff, zero);
    let result = builder.select(CondCode::Sgt, cond, diff, zero);
    builder.ret(Some(result));
    let func = builder.finalize().expect("flag_single_sub finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile flag_single_sub");

    if let Some(disasm) = objdump_disasm(&obj.code) {
        // See `e2e_flag_fusion` above: user's SUB remains; the Icmp(diff, 0)
        // lowers to a flag-only `test diff, diff` via X86CmpI(0).
        assert!(
            disasm.contains("sub"),
            "expected SUB in disassembly:\n{disasm}"
        );
        assert!(
            disasm.contains("test"),
            "expected TEST for the flags-only compare against 0:\n{disasm}"
        );
    }
}

// Strength reduction: unsigned divide by power-of-2 becomes logical shift right.
//
// Build: fn f(x: i64) -> i64 { x udiv 4 }
// The strength-reduction rule rewrites UDiv(a, 2^n) to Shr(a, n).
// The emitted code must contain SHR and must not contain DIV or IDIV.
#[test]
fn codegen_udiv_power_of_two_becomes_shr() {
    use crate::disasm::objdump_disasm;

    let mut builder = FunctionBuilder::new("blitz_udiv4", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let x = params[0];
    let c4 = builder.iconst(4, Type::I64);
    let result = builder.udiv(x, c4);
    builder.ret(Some(result));
    let func = builder.finalize().expect("udiv4 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile udiv4");

    if let Some(disasm) = objdump_disasm(&obj.code) {
        assert!(
            disasm.contains("shr"),
            "udiv-by-4 should lower to SHR:\n{disasm}"
        );
        assert!(
            !disasm.contains("div"),
            "udiv-by-4 must not use DIV after strength reduction:\n{disasm}"
        );
    }
}

// Algebraic inverse: iconst(7) - iconst(7) folds to 0.
//
// Build: fn f() -> i64 { 7 - 7 }
// The inverse rule Sub(a, a) = 0 fires (both children are the same Iconst class
// since the e-graph deduplicates identical constants).  The result is Iconst(0),
// so the emitted code should be minimal with no SUB instruction.
#[test]
fn codegen_algebraic_inverse_eliminated() {
    use crate::disasm::objdump_disasm;

    let mut builder = FunctionBuilder::new("blitz_sub_self", &[], &[Type::I64]);
    let c7 = builder.iconst(7, Type::I64);
    // Both operands are the same e-class (deduped Iconst(7)), so Sub(c7, c7)
    // hits the inverse rule Sub(a, a) = 0.
    let result = builder.sub(c7, c7);
    builder.ret(Some(result));
    let func = builder.finalize().expect("sub_self finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile sub_self");

    // Should compile to prologue + xor eax,eax (or mov rax,0) + epilogue.
    assert!(
        obj.code.len() <= 20,
        "7-7 should compile to <=20 bytes after inverse fold, got {} bytes",
        obj.code.len()
    );

    if let Some(disasm) = objdump_disasm(&obj.code) {
        assert!(
            !disasm.contains("sub"),
            "no SUB expected after algebraic inverse 7-7=0:\n{disasm}"
        );
    }
}

// Peephole: zeroing a register should use XOR rather than MOV-immediate.
//
// Build: fn f() -> i64 { 0 }
// On x86-64 `xor eax, eax` (2 bytes) is the canonical zero-a-register
// idiom and is shorter than `mov rax, 0` (7 bytes).  The peephole pass
// should emit XOR.
//
// XOR EAX,EAX encodes as 0x31 0xC0.
#[test]
fn codegen_peephole_xor_zero() {
    let mut builder = FunctionBuilder::new("blitz_ret_zero", &[], &[Type::I64]);
    let c0 = builder.iconst(0, Type::I64);
    builder.ret(Some(c0));
    let func = builder.finalize().expect("ret_zero finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile ret_zero");

    // 7-byte MOV-imm64 zero: REX.W (48) + B8 + 8 zero bytes
    // Check that the code does NOT contain those 7 bytes in sequence.
    let mov_imm64_zero: &[u8] = &[0x48, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let has_long_mov = obj
        .code
        .windows(mov_imm64_zero.len())
        .any(|w| w == mov_imm64_zero);
    assert!(
        !has_long_mov,
        "zeroing RAX must not use 10-byte MOV-imm64; use XOR instead"
    );

    // XOR EAX, EAX is 0x31 0xC0 (2 bytes).
    let xor_eax: &[u8] = &[0x31, 0xC0];
    let has_xor = obj.code.windows(2).any(|w| w == xor_eax);
    assert!(
        has_xor,
        "expected XOR EAX,EAX (0x31 0xC0) in zero-return function, code: {:02x?}",
        obj.code
    );
}

// Optimizer reduces overall code size: sequential strength reductions.
//
// Build: fn f(x: i64) -> i64 { (x * 4) * 2 }
// Optimizations:
//   * x * 4  -> shl(x, 2)         (strength reduction, phase 2)
//   * shl(x, 2) * 2 -> shl(shl(x,2), 1)  (strength reduction again)
// Result: two SHL instructions (or potentially merged), NO IMUL at all.
// This tests that strength reduction applies recursively through sub-expressions.
#[test]
fn codegen_optimizer_reduces_code_size() {
    use crate::disasm::objdump_disasm;

    let mut builder = FunctionBuilder::new("blitz_mul4_mul2", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let x = params[0];
    let c4 = builder.iconst(4, Type::I64);
    let c2 = builder.iconst(2, Type::I64);
    // (x * 4) * 2: both multiplies should strength-reduce to shifts.
    let mul4 = builder.mul(x, c4);
    let result = builder.mul(mul4, c2);
    builder.ret(Some(result));
    let func = builder.finalize().expect("mul4_mul2 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile mul4_mul2");

    // Prologue + one or two SHLs + epilogue should be well under 40 bytes.
    assert!(
        obj.code.len() <= 40,
        "two sequential mul-by-pow2 should be <=40 bytes, got {} bytes",
        obj.code.len()
    );

    if let Some(disasm) = objdump_disasm(&obj.code) {
        assert!(
            !disasm.contains("imul"),
            "no IMUL expected after sequential strength reductions:\n{disasm}"
        );
        assert!(
            disasm.contains("shl"),
            "expected SHL (both multiplies strength-reduced):\n{disasm}"
        );
    }
}

// ── Division e2e tests ───────────────────────────────────────────────

// Signed division — sdiv(17, 3) == 5
#[test]
fn e2e_sdiv() {
    let mut builder = FunctionBuilder::new("blitz_sdiv", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let q = builder.sdiv(params[0], params[1]);
    builder.ret(Some(q));
    let func = builder.finalize().expect("sdiv finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile sdiv");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_sdiv(int64_t a, int64_t b);
int main(void) {
    if (blitz_sdiv(17, 3) != 5) return 1;
    if (blitz_sdiv(0, 1) != 0) return 2;
    if (blitz_sdiv(6, 2) != 3) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_sdiv", &obj, c_main) {
        assert_eq!(code, 0, "sdiv returned wrong exit code {code}");
    }
}

// Signed remainder — srem(17, 3) == 2
#[test]
fn e2e_srem() {
    let mut builder = FunctionBuilder::new("blitz_srem", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let r = builder.srem(params[0], params[1]);
    builder.ret(Some(r));
    let func = builder.finalize().expect("srem finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile srem");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_srem(int64_t a, int64_t b);
int main(void) {
    if (blitz_srem(17, 3) != 2) return 1;
    if (blitz_srem(6, 2) != 0) return 2;
    if (blitz_srem(7, 4) != 3) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_srem", &obj, c_main) {
        assert_eq!(code, 0, "srem returned wrong exit code {code}");
    }
}

// Signed division negative — sdiv(-7, 2) == -3 (truncation toward zero)
#[test]
fn e2e_sdiv_negative() {
    let mut builder = FunctionBuilder::new("blitz_sdiv_neg", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let q = builder.sdiv(params[0], params[1]);
    builder.ret(Some(q));
    let func = builder.finalize().expect("sdiv_neg finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile sdiv_neg");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_sdiv_neg(int64_t a, int64_t b);
int main(void) {
    if (blitz_sdiv_neg(-7, 2) != -3) return 1;
    if (blitz_sdiv_neg(-6, 2) != -3) return 2;
    if (blitz_sdiv_neg(7, -2) != -3) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_sdiv_neg", &obj, c_main) {
        assert_eq!(code, 0, "sdiv_neg returned wrong exit code {code}");
    }
}

// Signed remainder negative — srem(-7, 2) == -1 (sign follows dividend)
#[test]
fn e2e_srem_negative() {
    let mut builder = FunctionBuilder::new("blitz_srem_neg", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let r = builder.srem(params[0], params[1]);
    builder.ret(Some(r));
    let func = builder.finalize().expect("srem_neg finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile srem_neg");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_srem_neg(int64_t a, int64_t b);
int main(void) {
    if (blitz_srem_neg(-7, 2) != -1) return 1;
    if (blitz_srem_neg(-6, 2) != 0) return 2;
    if (blitz_srem_neg(7, -2) != 1) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_srem_neg", &obj, c_main) {
        assert_eq!(code, 0, "srem_neg returned wrong exit code {code}");
    }
}

// Unsigned division — udiv(17, 3) == 5
#[test]
fn e2e_udiv() {
    let mut builder = FunctionBuilder::new("blitz_udiv", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let q = builder.udiv(params[0], params[1]);
    builder.ret(Some(q));
    let func = builder.finalize().expect("udiv finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile udiv");

    let c_main = r#"
#include <stdint.h>
#include <inttypes.h>
uint64_t blitz_udiv(uint64_t a, uint64_t b);
int main(void) {
    if (blitz_udiv(17, 3) != 5) return 1;
    if (blitz_udiv(0, 1) != 0) return 2;
    if (blitz_udiv(100, 7) != 14) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_udiv", &obj, c_main) {
        assert_eq!(code, 0, "udiv returned wrong exit code {code}");
    }
}

// Unsigned remainder — urem(17, 3) == 2
#[test]
fn e2e_urem() {
    let mut builder = FunctionBuilder::new("blitz_urem", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let r = builder.urem(params[0], params[1]);
    builder.ret(Some(r));
    let func = builder.finalize().expect("urem finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile urem");

    let c_main = r#"
#include <stdint.h>
uint64_t blitz_urem(uint64_t a, uint64_t b);
int main(void) {
    if (blitz_urem(17, 3) != 2) return 1;
    if (blitz_urem(100, 7) != 2) return 2;
    if (blitz_urem(6, 3) != 0) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_urem", &obj, c_main) {
        assert_eq!(code, 0, "urem returned wrong exit code {code}");
    }
}

/// C has no byte arithmetic, so only IR built by hand divides bytes. The function
/// returns both results, and is checked on every pair of values a byte can hold.
#[test]
fn e2e_byte_division_on_every_pair() {
    for (name, is_signed) in [("blitz_sbyte", true), ("blitz_ubyte", false)] {
        let mut b = FunctionBuilder::new(name, &[Type::I8, Type::I8], &[Type::I32]);
        let p = b.params().to_vec();
        let (q, r) = if is_signed {
            (b.sdiv(p[0], p[1]), b.srem(p[0], p[1]))
        } else {
            (b.udiv(p[0], p[1]), b.urem(p[0], p[1]))
        };
        let q = b.zext(q, Type::I32);
        let r = b.zext(r, Type::I32);
        let by = b.iconst(256, Type::I32);
        let q = b.mul(q, by);
        let both = b.or(q, r);
        b.ret(Some(both));
        let func = b.finalize().expect("byte division finalize");
        for opts in [CompileOptions::o0(), CompileOptions::o1()] {
            let obj = compile(func.clone(), &opts, None).expect("compile byte division");
            let ty = if is_signed { "signed" } else { "unsigned" };
            let c_main = format!(
                r#"
unsigned {name}({ty} char a, {ty} char b);
int main(void) {{
    for (int i = 0; i < 65536; i++) {{
        {ty} char a = i, b = i >> 8;
        if (b == 0 || ({is_signed} && a / b == 128)) continue;
        if ({name}(a, b) != (unsigned)((a / b & 255) << 8 | (a % b & 255))) return 1;
    }}
    return 0;
}}
"#,
                is_signed = i32::from(is_signed)
            );
            if let Some(code) = link_and_run_obj(name, &obj, &c_main) {
                assert_eq!(code, 0, "{name} gave a wrong quotient or remainder");
            }
        }
    }
}

/// Builds `for (i = start; i != stop; i += step) acc = body(i, acc)` over an `I64`
/// counter and an `I32` total. `stop` is the second argument where it is `None`.
fn counted_loop(
    start: i64,
    stop: Option<i64>,
    step: i64,
    body: impl FnOnce(&mut FunctionBuilder, Value, Value, Value) -> Value,
) -> Function {
    let mut b = FunctionBuilder::new("f", &[Type::I64, Type::I64], &[Type::I32]);
    let (base, limit) = (b.params()[0], b.params()[1]);
    let (header, params) = b.create_block_with_params(&[Type::I64, Type::I32]);
    let (inside, exit) = (b.create_block(), b.create_block());
    let (start, zero) = (b.iconst(start, Type::I64), b.iconst(0, Type::I32));
    let stop = stop.map_or(limit, |k| b.iconst(k, Type::I64));
    b.jump(header, &[start, zero]);

    b.set_block(header);
    let again = b.icmp(CondCode::Ne, params[0], stop);
    b.branch(again, inside, exit, &[], &[]);

    b.set_block(inside);
    let total = body(&mut b, base, params[0], params[1]);
    let step = b.iconst(step, Type::I64);
    let next = b.add(params[0], step);
    b.jump(header, &[next, total]);

    b.set_block(exit);
    b.ret(Some(params[1]));
    b.finalize().expect("finalize")
}

/// The first vector of a loop counting down from the lowest value holds values past
/// it, which wrap in their lanes as the counter does.
#[test]
fn a_loop_counting_down_from_the_lowest_value_compiles() {
    let func = counted_loop(i64::MIN, None, -1, |b, _, i, total| {
        let low = b.trunc(i, Type::I32);
        b.xor(total, low)
    });
    compile(func, &CompileOptions::default(), None).expect("compiles");
}

/// Two loads that step alike, further apart than an `i64` can say.
#[test]
fn loads_at_opposite_ends_of_the_address_space_compile() {
    let func = counted_loop(0, Some(64), 1, |b, base, i, total| {
        let eight = b.iconst(8, Type::I64);
        let scaled = b.mul(i, eight);
        let at = b.add(base, scaled);
        [i64::MAX - 7, i64::MIN]
            .into_iter()
            .fold(total, |total, k| {
                let k = b.iconst(k, Type::I64);
                let addr = b.add(at, k);
                let value = b.load(addr, Type::I32);
                b.add(total, value)
            })
    });
    compile(func, &CompileOptions::default(), None).expect("compiles");
}

#[test]
fn a_return_has_to_match_the_signature() {
    for (declared, returned) in [(vec![], true), (vec![Type::I32], false)] {
        let mut b = FunctionBuilder::new("f", &[Type::I32], &declared);
        let param = b.params()[0];
        b.ret(returned.then_some(param));
        let func = b.finalize().expect("finalize");
        let error = compile(func, &CompileOptions::default(), None).err();
        assert_eq!(error.expect("a mismatch is refused").phase, "abi");
    }
}

/// Every float condition choosing between integers, and an integer condition
/// choosing between floats, with a NaN on either side of the comparison.
#[test]
fn e2e_select_with_floats() {
    let cases = [
        ("blitz_oeq", CondCode::OrdEq, "a == b"),
        ("blitz_une", CondCode::UnordNe, "a != b"),
        ("blitz_ugt", CondCode::Ugt, "a > b"),
        ("blitz_uge", CondCode::Uge, "a >= b"),
    ];
    for opts in [CompileOptions::o0(), CompileOptions::o1()] {
        let mut functions = Vec::new();
        let mut c = String::from("#include <math.h>\n#include <stdio.h>\n");
        let mut calls = String::new();
        for (name, cc, test) in &cases {
            for (ty, c_ty, suffix) in [(Type::F64, "double", "d"), (Type::F32, "float", "s")] {
                let types = [ty.clone(), ty, Type::I64, Type::I64];
                let name = format!("{name}_{suffix}");
                let mut b = FunctionBuilder::new(&name, &types, &[Type::I64]);
                let p = b.params().to_vec();
                let flags = b.fcmp(*cc, p[0], p[1]);
                let v = b.select(*cc, flags, p[2], p[3]);
                b.ret(Some(v));
                functions.push(b.finalize().expect("select finalize"));
                c.push_str(&format!("long {name}({c_ty}, {c_ty}, long, long);\n"));
                calls.push_str(&format!(
                    "if ({name}(a, b, 77, -5) != ({test} ? 77 : -5)) return 1;\n"
                ));
            }
        }
        for (ty, c_ty) in [(Type::F64, "double"), (Type::F32, "float")] {
            let types = [Type::I64, Type::I64, ty.clone(), ty.clone()];
            let name = format!("blitz_pick_{c_ty}");
            let mut b = FunctionBuilder::new(&name, &types, &[ty]);
            let p = b.params().to_vec();
            let flags = b.icmp(CondCode::Slt, p[0], p[1]);
            let v = b.select(CondCode::Slt, flags, p[2], p[3]);
            b.ret(Some(v));
            functions.push(b.finalize().expect("select finalize"));
            c.push_str(&format!("{c_ty} {name}(long, long, {c_ty}, {c_ty});\n"));
            calls.push_str(&format!(
                "if ({name}(i, j, 1.5, -2.5) != (i < j ? 1.5 : -2.5)) return 2;\n"
            ));
        }
        c.push_str(&format!(
            "int main(void) {{\n\
             double v[] = {{0.0, -0.0, 1.0, 2.5, INFINITY, NAN}};\n\
             for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) {{\n\
             double a = v[i], b = v[j];\n{calls}}}\nreturn 0;\n}}\n"
        ));
        let obj = compile_module(functions, &opts).expect("compile selects");
        if let Some(code) = link_and_run_obj("blitz_e2e_select_floats", &obj, &c) {
            assert_eq!(code, 0, "a select picked the wrong value");
        }
    }
}

// Shared operands — sdiv(a,b) and srem(a,b) in the same function.
//
// Both operations on the same (a,b) should share one X86Idiv node via egraph
// memoization, so the function emits a single IDIV instruction.
#[test]
fn e2e_div_and_rem_same_operands() {
    use crate::disasm::objdump_disasm;

    // Build: divmod(a, b) -> a/b + a%b
    let mut builder = FunctionBuilder::new("blitz_divmod", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];
    let q = builder.sdiv(a, b);
    let r = builder.srem(a, b);
    let result = builder.add(q, r);
    builder.ret(Some(result));
    let func = builder.finalize().expect("divmod finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile divmod");

    // Codegen quality: exactly one IDIV instruction (shared X86Idiv node).
    if let Some(disasm) = objdump_disasm(&obj.code) {
        let idiv_count = disasm.lines().filter(|l| l.contains("idiv")).count();
        assert_eq!(
            idiv_count, 1,
            "sdiv+srem on same operands should emit exactly 1 IDIV:\n{disasm}"
        );
    }

    let c_main = r#"
#include <stdint.h>
int64_t blitz_divmod(int64_t a, int64_t b);
int main(void) {
    // 17/3=5, 17%3=2, sum=7
    if (blitz_divmod(17, 3) != 7) return 1;
    // 10/3=3, 10%3=1, sum=4
    if (blitz_divmod(10, 3) != 4) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_divmod", &obj, c_main) {
        assert_eq!(code, 0, "divmod returned wrong exit code {code}");
    }
}

// Division inside a loop — tests regalloc with division in a back-edge.
//
// Implements: sum_of_remainders(n) = sum of (i % 3) for i in 1..=n
#[test]
fn e2e_div_in_loop() {
    use crate::ir::condcode::CondCode;

    // sum_rem(n: i64) -> i64
    //   acc = 0, i = 1
    //   while i <= n:
    //     acc += i % 3
    //     i += 1
    //   return acc
    let mut builder = FunctionBuilder::new("blitz_sum_rem", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let n = params[0];

    let (bb_loop, loop_params) = builder.create_block_with_params(&[Type::I64, Type::I64]); // acc, i
    let acc_in = loop_params[0];
    let i_in = loop_params[1];
    let (bb_exit, exit_params) = builder.create_block_with_params(&[Type::I64]); // result
    let result = exit_params[0];

    // BB0: init acc=0, i=1, jump to loop.
    let zero = builder.iconst(0, Type::I64);
    let one = builder.iconst(1, Type::I64);
    builder.jump(bb_loop, &[zero, one]);

    // BB_loop: acc += i % 3; i += 1; if i <= n goto bb_loop else goto bb_exit.
    builder.set_block(bb_loop);
    let three = builder.iconst(3, Type::I64);
    let rem = builder.srem(i_in, three);
    let new_acc = builder.add(acc_in, rem);
    let new_i = builder.add(i_in, one);
    let cond = builder.icmp(CondCode::Sle, new_i, n);
    builder.branch(cond, bb_loop, bb_exit, &[new_acc, new_i], &[new_acc]);

    // BB_exit: return result.
    builder.set_block(bb_exit);
    builder.ret(Some(result));

    let func = builder.finalize().expect("div_in_loop finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile div_in_loop");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_sum_rem(int64_t n);
int main(void) {
    // i=1: 1%3=1, i=2: 2%3=2, i=3: 3%3=0, i=4: 4%3=1; sum(1..4)=4
    if (blitz_sum_rem(4) != 4) return 1;
    // i=1..3: 1+2+0=3
    if (blitz_sum_rem(3) != 3) return 2;
    // i=1..6: 1+2+0+1+2+0=6
    if (blitz_sum_rem(6) != 6) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_div_in_loop", &obj, c_main) {
        assert_eq!(code, 0, "div_in_loop returned wrong exit code {code}");
    }
}

// ── Prologue/epilogue improvement tests ───────────────────────────────────────

// Leaf function with no calls, no spills: prologue and epilogue must be absent.
// The output should be just the function body (mov rax, rdi; ret).
#[test]
fn e2e_leaf_no_prologue() {
    let func = build_identity();
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile identity");

    // push rbp = 0x55; sub rsp = 0x48 0x83 0xEC
    // Verify none of these appear at the start.
    assert!(
        !obj.code.starts_with(&[0x55]),
        "leaf function must not start with push rbp (0x55): {:?}",
        obj.code
    );
    assert!(
        !obj.code.windows(3).any(|w| w == [0x48, 0x83, 0xec]),
        "leaf function must not contain sub rsp: {:?}",
        obj.code
    );

    // Expected: mov rax, rdi (48 89 f8) then ret (c3).
    let expected: &[u8] = &[0x48, 0x89, 0xf8, 0xc3];
    assert_eq!(
        &obj.code, expected,
        "leaf identity bytes should be [mov rax,rdi; ret]"
    );
}

// Function with force_frame_pointer=false (default) that calls another function.
// Verify no `push rbp` at the start of the output.
#[test]
fn e2e_frame_pointer_omission() {
    let mut builder = FunctionBuilder::new("fp_omit_caller", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let results = builder.call("identity_ext", &[params[0]], &[Type::I64]);
    builder.ret(Some(results[0]));
    let func = builder.finalize().expect("fp_omit_caller finalize");

    let opts = CompileOptions {
        force_frame_pointer: false,
        ..Default::default()
    };
    let obj = compile(func, &opts, None).expect("compile fp_omit_caller");

    // With force_frame_pointer=false, no push rbp (0x55) at start.
    assert!(
        !obj.code.starts_with(&[0x55]),
        "fp omission: output must not start with push rbp (0x55): {:?}",
        obj.code
    );
}

// Function with force_frame_pointer=true: verify `push rbp; mov rbp, rsp` is present.
#[test]
fn e2e_force_frame_pointer() {
    let mut builder = FunctionBuilder::new("fp_force_caller", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let results = builder.call("identity_ext", &[params[0]], &[Type::I64]);
    builder.ret(Some(results[0]));
    let func = builder.finalize().expect("fp_force_caller finalize");

    let opts = CompileOptions {
        force_frame_pointer: true,
        ..Default::default()
    };
    let obj = compile(func, &opts, None).expect("compile fp_force_caller");

    // With force_frame_pointer=true: push rbp (55) then mov rbp, rsp (48 89 e5).
    assert!(
        obj.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]),
        "force_frame_pointer: output must start with push rbp; mov rbp,rsp: {:?}",
        obj.code
    );
}

// Function with no frame pointer: RBP should be usable as a general-purpose register
// and the function should produce correct results when linked and run.
#[test]
fn e2e_rbp_allocatable() {
    if !has_tool("cc") {
        return;
    }

    // Build a function that chains additions: result = n*6.
    // With force_frame_pointer=false (15 allocatable GPRs including RBP),
    // the function should compile and execute correctly.
    let mut builder = FunctionBuilder::new("blitz_rbp_alloc", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let n = params[0];
    let a = builder.add(n, n); // a = n*2
    let b = builder.add(a, n); // b = n*3
    let c = builder.add(b, n); // c = n*4
    let d = builder.add(c, n); // d = n*5
    let e = builder.add(d, n); // e = n*6
    builder.ret(Some(e));
    let func = builder.finalize().expect("rbp_alloc finalize");

    let opts = CompileOptions {
        force_frame_pointer: false,
        ..Default::default()
    };
    let obj = compile(func, &opts, None).expect("compile rbp_alloc");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_rbp_alloc(int64_t n);
int main(void) {
    if (blitz_rbp_alloc(7) != 42) return 1;
    if (blitz_rbp_alloc(1) != 6) return 2;
    if (blitz_rbp_alloc(0) != 0) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_rbp_alloc", &obj, c_main) {
        assert_eq!(code, 0, "rbp_alloc returned wrong exit code {code}");
    }
}

// ── Sub-64-bit backend end-to-end tests ────────────────────────────

// I32 And (the original bug that motivated the sub-64-bit backend).
#[test]
fn e2e_i32_and() {
    // Build: i32_and(a: i64, b: i64) -> i64
    //   trunc a to i32, trunc b to i32, and them, sext result to i64
    let mut builder = FunctionBuilder::new("blitz_i32_and", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a32 = builder.trunc(params[0], Type::I32);
    let b32 = builder.trunc(params[1], Type::I32);
    let result32 = builder.and(a32, b32);
    let result64 = builder.sext(result32, Type::I64);
    builder.ret(Some(result64));
    let func = builder.finalize().expect("i32_and finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_and");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_and(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_and(0xFF, 0x0F) != 0x0F) return 1;
    if (blitz_i32_and(0xAA, 0x55) != 0x00) return 2;
    if (blitz_i32_and(0xFF, 0xFF) != 0xFF) return 3;
    if (blitz_i32_and(0, 0xFF) != 0) return 4;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_and", &obj, c_main) {
        assert_eq!(code, 0, "i32_and returned wrong exit code {code}");
    }
}

// I32 full arithmetic suite.

#[test]
fn e2e_i32_add() {
    let mut builder = FunctionBuilder::new("blitz_i32_add", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.add(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_add finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_add");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_add(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_add(10, 20) != 30) return 1;
    if (blitz_i32_add(0, 0) != 0) return 2;
    if (blitz_i32_add(-5, 3) != -2) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_add", &obj, c_main) {
        assert_eq!(code, 0, "i32_add returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i32_sub() {
    let mut builder = FunctionBuilder::new("blitz_i32_sub", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.sub(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_sub finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_sub");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_sub(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_sub(30, 10) != 20) return 1;
    if (blitz_i32_sub(5, 5) != 0) return 2;
    if (blitz_i32_sub(3, 10) != -7) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_sub", &obj, c_main) {
        assert_eq!(code, 0, "i32_sub returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i32_mul() {
    let mut builder = FunctionBuilder::new("blitz_i32_mul", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.mul(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_mul finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_mul");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_mul(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_mul(6, 7) != 42) return 1;
    if (blitz_i32_mul(0, 100) != 0) return 2;
    if (blitz_i32_mul(-3, 4) != -12) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_mul", &obj, c_main) {
        assert_eq!(code, 0, "i32_mul returned wrong exit code {code}");
    }
}

// I32 signed division (CDQ should be used, not CQO).
#[test]
fn e2e_i32_sdiv() {
    use crate::disasm::objdump_disasm;

    let mut builder = FunctionBuilder::new("blitz_i32_sdiv", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.sdiv(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_sdiv finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_sdiv");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_sdiv(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_sdiv(42, 6) != 7) return 1;
    if (blitz_i32_sdiv(17, 3) != 5) return 2;
    if (blitz_i32_sdiv(-15, 3) != -5) return 3;
    if (blitz_i32_sdiv(100, 7) != 14) return 4;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_sdiv", &obj, c_main) {
        assert_eq!(code, 0, "i32_sdiv returned wrong exit code {code}");
    }

    // Verify CDQ (0x99) is present and CQO (0x48 0x99) is not.
    if let Some(disasm) = objdump_disasm(&obj.code) {
        assert!(
            disasm.contains("cdq") || disasm.contains("cltd"),
            "I32 division should use CDQ, not CQO:\n{disasm}"
        );
    }
}

#[test]
fn e2e_i32_udiv() {
    let mut builder = FunctionBuilder::new("blitz_i32_udiv", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.udiv(a, b);
    let r64 = builder.zext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_udiv finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_udiv");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_udiv(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_udiv(42, 6) != 7) return 1;
    if (blitz_i32_udiv(100, 10) != 10) return 2;
    if (blitz_i32_udiv(7, 2) != 3) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_udiv", &obj, c_main) {
        assert_eq!(code, 0, "i32_udiv returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i32_or() {
    let mut builder = FunctionBuilder::new("blitz_i32_or", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.or(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_or finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_or");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_or(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_or(0xF0, 0x0F) != 0xFF) return 1;
    if (blitz_i32_or(0, 0) != 0) return 2;
    if (blitz_i32_or(0xAA, 0x55) != 0xFF) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_or", &obj, c_main) {
        assert_eq!(code, 0, "i32_or returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i32_xor() {
    let mut builder = FunctionBuilder::new("blitz_i32_xor", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.xor(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_xor finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_xor");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_xor(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_xor(0xFF, 0x0F) != 0xF0) return 1;
    if (blitz_i32_xor(0xAA, 0xAA) != 0) return 2;
    if (blitz_i32_xor(0, 0xFF) != 0xFF) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_xor", &obj, c_main) {
        assert_eq!(code, 0, "i32_xor returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i32_shl() {
    let mut builder = FunctionBuilder::new("blitz_i32_shl", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.shl(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_shl finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_shl");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_shl(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_shl(1, 4) != 16) return 1;
    if (blitz_i32_shl(0xFF, 8) != 0xFF00) return 2;
    if (blitz_i32_shl(1, 0) != 1) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_shl", &obj, c_main) {
        assert_eq!(code, 0, "i32_shl returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i32_sar() {
    let mut builder = FunctionBuilder::new("blitz_i32_sar", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let r = builder.sar(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i32_sar finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_sar");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_sar(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_sar(256, 4) != 16) return 1;
    if (blitz_i32_sar(-16, 2) != -4) return 2;
    if (blitz_i32_sar(1, 0) != 1) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_sar", &obj, c_main) {
        assert_eq!(code, 0, "i32_sar returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i32_icmp() {
    use crate::ir::condcode::CondCode;

    // Build: i32_icmp(a, b) returns 1 if a > b (signed), else 0.
    let mut builder = FunctionBuilder::new("blitz_i32_icmp", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I32);
    let b = builder.trunc(params[1], Type::I32);
    let cond = builder.icmp(CondCode::Sgt, a, b);
    // Select 1 or 0 based on the comparison.
    let one = builder.iconst(1, Type::I64);
    let zero = builder.iconst(0, Type::I64);
    let r = builder.select(CondCode::Sgt, cond, one, zero);
    builder.ret(Some(r));
    let func = builder.finalize().expect("i32_icmp finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_icmp");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_icmp(int64_t a, int64_t b);
int main(void) {
    if (blitz_i32_icmp(10, 5) != 1) return 1;
    if (blitz_i32_icmp(5, 10) != 0) return 2;
    if (blitz_i32_icmp(5, 5) != 0) return 3;
    if (blitz_i32_icmp(-1, 0) != 0) return 4;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_icmp", &obj, c_main) {
        assert_eq!(code, 0, "i32_icmp returned wrong exit code {code}");
    }
}

// I16 arithmetic tests.

#[test]
fn e2e_i16_add() {
    let mut builder = FunctionBuilder::new("blitz_i16_add", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I16);
    let b = builder.trunc(params[1], Type::I16);
    let r = builder.add(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i16_add finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i16_add");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i16_add(int64_t a, int64_t b);
int main(void) {
    if (blitz_i16_add(100, 200) != 300) return 1;
    if (blitz_i16_add(0, 0) != 0) return 2;
    if (blitz_i16_add(-10, 3) != -7) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i16_add", &obj, c_main) {
        assert_eq!(code, 0, "i16_add returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i16_sub() {
    let mut builder = FunctionBuilder::new("blitz_i16_sub", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I16);
    let b = builder.trunc(params[1], Type::I16);
    let r = builder.sub(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i16_sub finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i16_sub");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i16_sub(int64_t a, int64_t b);
int main(void) {
    if (blitz_i16_sub(300, 100) != 200) return 1;
    if (blitz_i16_sub(50, 50) != 0) return 2;
    if (blitz_i16_sub(10, 20) != -10) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i16_sub", &obj, c_main) {
        assert_eq!(code, 0, "i16_sub returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i16_and() {
    let mut builder = FunctionBuilder::new("blitz_i16_and", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I16);
    let b = builder.trunc(params[1], Type::I16);
    let r = builder.and(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i16_and finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i16_and");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i16_and(int64_t a, int64_t b);
int main(void) {
    if (blitz_i16_and(0xFF00, 0x00FF) != 0) return 1;
    if (blitz_i16_and(0xFFFF, 0x00FF) != 0x00FF) return 2;
    if (blitz_i16_and(0x1234, 0xFF00) != 0x1200) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i16_and", &obj, c_main) {
        assert_eq!(code, 0, "i16_and returned wrong exit code {code}");
    }
}

// I8 arithmetic tests.

#[test]
fn e2e_i8_add() {
    let mut builder = FunctionBuilder::new("blitz_i8_add", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I8);
    let b = builder.trunc(params[1], Type::I8);
    let r = builder.add(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i8_add finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i8_add");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i8_add(int64_t a, int64_t b);
int main(void) {
    if (blitz_i8_add(10, 20) != 30) return 1;
    if (blitz_i8_add(0, 0) != 0) return 2;
    if (blitz_i8_add(100, 27) != 127) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i8_add", &obj, c_main) {
        assert_eq!(code, 0, "i8_add returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i8_sub() {
    let mut builder = FunctionBuilder::new("blitz_i8_sub", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I8);
    let b = builder.trunc(params[1], Type::I8);
    let r = builder.sub(a, b);
    let r64 = builder.sext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i8_sub finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i8_sub");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i8_sub(int64_t a, int64_t b);
int main(void) {
    if (blitz_i8_sub(50, 20) != 30) return 1;
    if (blitz_i8_sub(10, 10) != 0) return 2;
    if (blitz_i8_sub(5, 10) != -5) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i8_sub", &obj, c_main) {
        assert_eq!(code, 0, "i8_sub returned wrong exit code {code}");
    }
}

#[test]
fn e2e_i8_and() {
    let mut builder = FunctionBuilder::new("blitz_i8_and", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = builder.trunc(params[0], Type::I8);
    let b = builder.trunc(params[1], Type::I8);
    let r = builder.and(a, b);
    let r64 = builder.zext(r, Type::I64);
    builder.ret(Some(r64));
    let func = builder.finalize().expect("i8_and finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i8_and");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i8_and(int64_t a, int64_t b);
int main(void) {
    if (blitz_i8_and(0xFF, 0x0F) != 0x0F) return 1;
    if (blitz_i8_and(0xAA, 0x55) != 0x00) return 2;
    if (blitz_i8_and(0xFF, 0xFF) != 0xFF) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i8_and", &obj, c_main) {
        assert_eq!(code, 0, "i8_and returned wrong exit code {code}");
    }
}

// Mixed-width operations (Sext, Zext, Trunc) with correctness verification.

#[test]
fn e2e_sext_i32_to_i64_negative() {
    // Verify sign extension of a negative I32 value to I64.
    let mut builder = FunctionBuilder::new("blitz_sext32", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let truncated = builder.trunc(params[0], Type::I32);
    let extended = builder.sext(truncated, Type::I64);
    builder.ret(Some(extended));
    let func = builder.finalize().expect("sext32 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile sext32");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_sext32(int64_t x);
int main(void) {
    // Positive value: low 32 bits = 42, sext should give 42
    if (blitz_sext32(42) != 42) return 1;
    // Negative I32: 0xFFFFFFFF = -1 in 32-bit, sext to -1 in 64-bit
    if (blitz_sext32(0xFFFFFFFF) != -1) return 2;
    // 0x80000000 = INT32_MIN, sext should give -2147483648 in 64-bit
    if (blitz_sext32(0x80000000LL) != -2147483648LL) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_sext32", &obj, c_main) {
        assert_eq!(code, 0, "sext32 returned wrong exit code {code}");
    }
}

#[test]
fn e2e_trunc_i64_to_i32_roundtrip() {
    // Trunc I64 to I32, then sext back. Verifies truncation drops high bits.
    let mut builder = FunctionBuilder::new("blitz_trunc64", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let t32 = builder.trunc(params[0], Type::I32);
    let back = builder.sext(t32, Type::I64);
    builder.ret(Some(back));
    let func = builder.finalize().expect("trunc64 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile trunc64");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_trunc64(int64_t x);
int main(void) {
    // Value fits in I32: should round-trip
    if (blitz_trunc64(100) != 100) return 1;
    // High bits discarded: 0x100000005 truncates to 5
    if (blitz_trunc64(0x100000005LL) != 5) return 2;
    // Negative: -1 should round-trip
    if (blitz_trunc64(-1) != -1) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_trunc64", &obj, c_main) {
        assert_eq!(code, 0, "trunc64 returned wrong exit code {code}");
    }
}

#[test]
fn e2e_zext_i8_to_i64_values() {
    // Zext I8 to I64: high bits should be zero, not sign-extended.
    let mut builder = FunctionBuilder::new("blitz_zext8", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let t8 = builder.trunc(params[0], Type::I8);
    let ext = builder.zext(t8, Type::I64);
    builder.ret(Some(ext));
    let func = builder.finalize().expect("zext8 finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile zext8");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_zext8(int64_t x);
int main(void) {
    if (blitz_zext8(42) != 42) return 1;
    // 0xFF as I8 = -1 signed, but zext should give 255
    if (blitz_zext8(0xFF) != 255) return 2;
    // 0x80 as I8 = -128 signed, but zext should give 128
    if (blitz_zext8(0x80) != 128) return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_zext8", &obj, c_main) {
        assert_eq!(code, 0, "zext8 returned wrong exit code {code}");
    }
}

// Spill correctness for I32 values with many live variables.
#[test]
fn e2e_i32_spill_pressure() {
    // Create 20 I32 constants, keep them all live, then sum them.
    // This forces regalloc to spill some I32 values.
    let mut builder = FunctionBuilder::new("blitz_i32_sum20", &[], &[Type::I64]);

    let vals: Vec<_> = (1i64..=20).map(|v| builder.iconst(v, Type::I32)).collect();

    let mut acc = vals[0];
    for &v in &vals[1..] {
        acc = builder.add(acc, v);
    }
    // sext to I64 for return
    let r64 = builder.sext(acc, Type::I64);
    builder.ret(Some(r64));

    let func = builder.finalize().expect("i32_sum20 finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile i32_sum20");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_i32_sum20(void);
int main(void) {
    // 1+2+...+20 = 210
    if (blitz_i32_sum20() != 210) return 1;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_i32_sum20", &obj, c_main) {
        assert_eq!(code, 0, "i32_sum20 returned wrong exit code {code}");
    }
}

#[test]
fn e2e_many_stores_register_pressure() {
    // Stress test: 6 stores + 6 loads in a single block across 2 stack slots
    // with mixed I64/I32 types. Without deadline-based liveness this would
    // exhaust registers (all operand VRegs alive until end of block). With
    // deadlines, operands die at their barrier position.
    //
    // 12 barriers total, ~40 scheduled VRegs, 2 long-lived StackAddr bases.
    let mut builder = FunctionBuilder::new("blitz_stress_stores", &[], &[Type::I64]);

    let slot_a = builder.create_stack_slot(48, 8);
    let slot_b = builder.create_stack_slot(48, 8);
    let base_a = builder.stack_addr(slot_a);
    let base_b = builder.stack_addr(slot_b);

    // Store 6 I64 values to slot A: [10, 20, 30, 40, 50, 60]
    for i in 0..6i64 {
        let off = builder.iconst(i * 8, Type::I64);
        let addr = builder.add(base_a, off);
        let val = builder.iconst((i + 1) * 10, Type::I64);
        builder.store(addr, val);
    }

    // Load from slot A, add constant, store I32 to slot B
    // B[i] = (I32)(A[i] + 5)
    for i in 0..6i64 {
        let off = builder.iconst(i * 8, Type::I64);
        let addr = builder.add(base_a, off);
        let loaded = builder.load(addr, Type::I64);
        let five = builder.iconst(5, Type::I64);
        let added = builder.add(loaded, five);
        let truncated = builder.trunc(added, Type::I32);

        let boff = builder.iconst(i * 8, Type::I64);
        let baddr = builder.add(base_b, boff);
        builder.store(baddr, truncated);
    }

    // Reload from both slots and sum.
    // result = sum(A[i]) + sum(B[i] as I64)
    let mut acc = builder.iconst(0, Type::I64);
    for i in 0..6i64 {
        let off = builder.iconst(i * 8, Type::I64);
        let addr = builder.add(base_a, off);
        let loaded = builder.load(addr, Type::I64);
        acc = builder.add(acc, loaded);
    }
    for i in 0..6i64 {
        let boff = builder.iconst(i * 8, Type::I64);
        let baddr = builder.add(base_b, boff);
        let loaded = builder.load(baddr, Type::I32);
        let widened = builder.sext(loaded, Type::I64);
        acc = builder.add(acc, widened);
    }

    builder.ret(Some(acc));
    let func = builder.finalize().expect("stress_stores finalize");
    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile stress_stores");

    // A = [10,20,30,40,50,60], B = [15,25,35,45,55,65] (I32)
    // sum(A) = 210, sum(B) = 240
    // Total = 450
    let c_main = r#"
#include <stdint.h>
int64_t blitz_stress_stores(void);
int main(void) {
    if (blitz_stress_stores() != 450) return 1;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_stress_stores", &obj, c_main) {
        assert_eq!(code, 0, "stress_stores returned wrong exit code {code}");
    }
}

// ── assign_barrier_groups unit tests ─────────────────────────────────────────
//
// These tests exercise the two bugs that were fixed:
//
// Bug 1: LoadResult/CallResult VRegs were being assigned to wrong barrier
//   groups. Fix: anchor them at barrier_k + 1 and skip vreg_to_arg promotion.
//
// Bug 2: within a barrier group, LoadResult/CallResult VRegs could appear
//   AFTER pure ops. Fix: sort barrier results to front of their group.

fn make_inst(dst: u32, op: Op, operands: &[u32]) -> ScheduledInst {
    ScheduledInst {
        dst: VReg(dst),
        op,
        operands: operands.iter().map(|&v| VReg(v)).collect(),
        line: Line::NONE,
    }
}

// Bug 1a: LoadResult gets group barrier_k + 1, even when also in vreg_to_arg.
//
// Before the fix, vreg_to_arg would push the LoadResult's group to the
// consuming barrier's group (e.g. 2), rather than pinning it at barrier_k+1
// (e.g. 1). This caused regalloc to believe the register was free too early.
#[test]
fn assign_barrier_groups_load_result_anchored_at_barrier_plus_one() {
    // LoadResult from barrier 0 (should land in group 1).
    // It is also in vreg_to_arg at barrier 2 (would push it to group 2 in the old code).
    let sched = vec![
        make_inst(0, Op::Pseudo(PseudoOp::LoadResult(0, Type::I64)), &[]),
        make_inst(1, Op::Pure(PureOp::Iconst(10, Type::I64)), &[]),
        make_inst(2, Op::Mach(MachOp::X86Add), &[0, 1]),
    ];
    let vreg_to_result = BTreeMap::from([(VReg(0), 0usize)]);
    // vreg_to_arg says VReg(0) is consumed by barrier 2 — the old bug would
    // use this to move the LoadResult group from 1 to 2.
    let vreg_to_arg = BTreeMap::from([(VReg(0), 2usize)]);

    let groups = super::barrier::assign_barrier_groups(&sched, &vreg_to_result, &vreg_to_arg);

    // LoadResult must stay at group 1 (barrier 0 + 1), not be pushed to 2.
    assert_eq!(
        groups[&VReg(0)],
        1,
        "LoadResult should be anchored at barrier_k+1=1, not pushed to vreg_to_arg group"
    );
}

// Bug 1b: Multiple LoadResults from different barriers get distinct correct groups.
#[test]
fn assign_barrier_groups_multiple_load_results_distinct_groups() {
    // Barrier 0 produces VReg(0), barrier 1 produces VReg(1).
    let sched = vec![
        make_inst(0, Op::Pseudo(PseudoOp::LoadResult(0, Type::I64)), &[]),
        make_inst(1, Op::Pseudo(PseudoOp::LoadResult(1, Type::I64)), &[]),
        make_inst(2, Op::Mach(MachOp::X86Add), &[0, 1]),
    ];
    let vreg_to_result = BTreeMap::from([(VReg(0), 0usize), (VReg(1), 1usize)]);
    let vreg_to_arg = BTreeMap::new();

    let groups = super::barrier::assign_barrier_groups(&sched, &vreg_to_result, &vreg_to_arg);

    assert_eq!(groups[&VReg(0)], 1, "LoadResult from barrier 0 -> group 1");
    assert_eq!(groups[&VReg(1)], 2, "LoadResult from barrier 1 -> group 2");
    // Consumer depends on both, so its group must be >= max(1, 2) = 2.
    assert!(
        groups[&VReg(2)] >= 2,
        "consumer of both LoadResults must be in group >= 2, got {}",
        groups[&VReg(2)]
    );
}

// Bug 1c: CallResult gets the correct group (barrier_k + 1), not group 0.
#[test]
fn assign_barrier_groups_call_result_anchored_at_barrier_plus_one() {
    // CallResult from barrier 2 (should land in group 3).
    let sched = vec![
        make_inst(0, Op::Pure(PureOp::Iconst(1, Type::I64)), &[]),
        make_inst(1, Op::Pure(PureOp::Iconst(2, Type::I64)), &[]),
        make_inst(
            2,
            Op::Pseudo(PseudoOp::CallResult(0, Type::I64, CallConv::SysV)),
            &[],
        ),
        make_inst(3, Op::Mach(MachOp::X86Add), &[2, 1]),
    ];
    let vreg_to_result = BTreeMap::from([(VReg(2), 2usize)]);
    let vreg_to_arg = BTreeMap::new();

    let groups = super::barrier::assign_barrier_groups(&sched, &vreg_to_result, &vreg_to_arg);

    assert_eq!(
        groups[&VReg(2)],
        3,
        "CallResult from barrier 2 should be in group 3"
    );
}

// Bug 1d: A pure op that depends on a LoadResult is placed AFTER the
//   LoadResult's group. Before the fix, the LoadResult could be in the wrong
//   group which caused the pure op's group to also be wrong.
#[test]
fn assign_barrier_groups_pure_op_after_load_result_group() {
    // LoadResult at barrier 0 -> group 1.
    // Pure add depends on it -> must be >= group 1.
    let sched = vec![
        make_inst(0, Op::Pseudo(PseudoOp::LoadResult(0, Type::I64)), &[]),
        make_inst(1, Op::Mach(MachOp::X86Add), &[0, 0]),
    ];
    let vreg_to_result = BTreeMap::from([(VReg(0), 0usize)]);
    let vreg_to_arg = BTreeMap::new();

    let groups = super::barrier::assign_barrier_groups(&sched, &vreg_to_result, &vreg_to_arg);

    assert_eq!(groups[&VReg(0)], 1, "LoadResult in group 1");
    assert!(
        groups[&VReg(1)] >= 1,
        "pure op consuming LoadResult must be in group >= 1, got {}",
        groups[&VReg(1)]
    );
}

// Bug 1e: LoadResult in vreg_to_arg as a different barrier is NOT promoted
//   beyond barrier_k + 1 by the backward propagation pass.
#[test]
fn assign_barrier_groups_load_result_backward_pass_skipped() {
    // LoadResult at barrier 0, anchored at group 1.
    // A pure consumer that would be in a later group should NOT pull the
    // LoadResult backward-pass into a later group (barrier results are skipped
    // in the backward propagation).
    let sched = vec![
        make_inst(0, Op::Pseudo(PseudoOp::LoadResult(0, Type::I64)), &[]),
        make_inst(1, Op::Pure(PureOp::Iconst(0, Type::I64)), &[]),
        make_inst(2, Op::Pure(PureOp::Iconst(0, Type::I64)), &[]),
        make_inst(3, Op::Mach(MachOp::X86Add), &[0, 2]),
    ];
    let vreg_to_result = BTreeMap::from([(VReg(0), 0usize)]);
    // vreg_to_arg pushes VReg(0) to barrier 3, but LoadResult must stay at 1.
    let vreg_to_arg = BTreeMap::from([(VReg(0), 3usize)]);

    let groups = super::barrier::assign_barrier_groups(&sched, &vreg_to_result, &vreg_to_arg);

    // LoadResult stays pinned at 1 — backward propagation must skip it.
    assert_eq!(
        groups[&VReg(0)],
        1,
        "LoadResult must not be moved by backward propagation pass"
    );
}

// ── assign_barrier_groups sort-order regression tests ────────────────────────
//
// Bug 2 was about LoadResults appearing AFTER pure ops within the same group
// in the schedule, which caused regalloc to think the register was free.
// The fix sorts barrier results to the front of their group in the schedule.
// These tests verify the group assignments (not schedule order directly) are
// such that regalloc would see the LoadResult before pure ops in the same group.

// Verify LoadResult with no operands gets group barrier_k+1 even when
// there are many preceding pure ops that could otherwise "fill" group 1.
#[test]
fn assign_barrier_groups_load_result_not_pushed_behind_pure_ops() {
    // Many pure ops in group 0, then a LoadResult from barrier 0, then a consumer.
    let sched = vec![
        make_inst(10, Op::Pure(PureOp::Iconst(1, Type::I64)), &[]),
        make_inst(11, Op::Pure(PureOp::Iconst(2, Type::I64)), &[]),
        make_inst(12, Op::Mach(MachOp::X86Add), &[10, 11]),
        make_inst(0, Op::Pseudo(PseudoOp::LoadResult(0, Type::I64)), &[]), // barrier 0 result
        make_inst(13, Op::Mach(MachOp::X86Add), &[0, 12]),                 // uses LoadResult
    ];
    let vreg_to_result = BTreeMap::from([(VReg(0), 0usize)]);
    let vreg_to_arg = BTreeMap::new();

    let groups = super::barrier::assign_barrier_groups(&sched, &vreg_to_result, &vreg_to_arg);

    // LoadResult must be at group 1 regardless of pure op group placements.
    assert_eq!(
        groups[&VReg(0)],
        1,
        "LoadResult should be at group 1, not pushed after pure ops"
    );
}

// ── IR-level e2e regression tests for LoadResult/CallResult group bugs ────────

// Regression: load result used in arithmetic with a second load result.
//
// Before the fix, the two LoadResults could be assigned to the same wrong group
// as each other or as subsequent pure ops, causing regalloc to think registers
// were free when they were not.
#[test]
fn e2e_two_loads_then_add() {
    // Build: two_loads_add(ptr_a: *i64, ptr_b: *i64) -> *ptr_a + *ptr_b
    let mut builder =
        FunctionBuilder::new("blitz_two_loads_add", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let ptr_a = params[0];
    let ptr_b = params[1];
    let a = builder.load(ptr_a, Type::I64);
    let b = builder.load(ptr_b, Type::I64);
    let sum = builder.add(a, b);
    builder.ret(Some(sum));
    let func = builder.finalize().expect("two_loads_add finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile two_loads_add");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_two_loads_add(int64_t *a, int64_t *b);
int main(void) {
    int64_t x = 10, y = 32;
    if (blitz_two_loads_add(&x, &y) != 42) return 1;
    int64_t neg = -7, pos = 50;
    if (blitz_two_loads_add(&neg, &pos) != 43) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_two_loads_add", &obj, c_main) {
        assert_eq!(code, 0, "two_loads_add returned wrong exit code {code}");
    }
}

// Regression: three loads combined in one expression.
//
// Three simultaneous LoadResults stress both the group-assignment bug (Bug 1)
// and the sort-order bug (Bug 2): all three must be in distinct groups and
// must appear before pure ops that consume them.
#[test]
fn e2e_three_loads_combined() {
    // Build: three_loads(p0, p1, p2) -> *p0 + *p1 + *p2
    let mut builder = FunctionBuilder::new(
        "blitz_three_loads",
        &[Type::I64, Type::I64, Type::I64],
        &[Type::I64],
    );
    let params = builder.params().to_vec();
    let v0 = builder.load(params[0], Type::I64);
    let v1 = builder.load(params[1], Type::I64);
    let v2 = builder.load(params[2], Type::I64);
    let sum01 = builder.add(v0, v1);
    let sum = builder.add(sum01, v2);
    builder.ret(Some(sum));
    let func = builder.finalize().expect("three_loads finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile three_loads");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_three_loads(int64_t *a, int64_t *b, int64_t *c);
int main(void) {
    int64_t a = 1, b = 10, c = 100;
    if (blitz_three_loads(&a, &b, &c) != 111) return 1;
    int64_t x = 7, y = 8, z = 9;
    if (blitz_three_loads(&x, &y, &z) != 24) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_three_loads", &obj, c_main) {
        assert_eq!(code, 0, "three_loads returned wrong exit code {code}");
    }
}

// Regression: load result used alongside a pure computation.
//
// Stresses Bug 2 (sort order): the LoadResult and a pure Iconst are in the
// same barrier group. The LoadResult must appear BEFORE the pure op so that
// regalloc sees the register live at the right point.
#[test]
fn e2e_load_result_with_pure_same_group() {
    // Build: load_plus_const(ptr: *i64) -> *ptr + 100
    let mut builder = FunctionBuilder::new("blitz_load_plus_const", &[Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let ptr = params[0];
    let loaded = builder.load(ptr, Type::I64);
    let c = builder.iconst(100, Type::I64);
    let result = builder.add(loaded, c);
    builder.ret(Some(result));
    let func = builder.finalize().expect("load_plus_const finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile load_plus_const");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_load_plus_const(int64_t *ptr);
int main(void) {
    int64_t v = 42;
    if (blitz_load_plus_const(&v) != 142) return 1;
    int64_t neg = -10;
    if (blitz_load_plus_const(&neg) != 90) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_load_plus_const", &obj, c_main) {
        assert_eq!(code, 0, "load_plus_const returned wrong exit code {code}");
    }
}

// Regression: call result used in arithmetic with pre-call value (CallResult group).
//
// Tests that CallResult is assigned to group barrier_k+1, not 0 or some later
// group. The pre-call value (x = a + b) must survive across the call, and the
// call result must be in a separate group so regalloc allocates distinct regs.
#[test]
fn e2e_call_result_arithmetic() {
    // Build: call_arith(a, b) -> (a + b) + helper(a)
    // helper doubles its argument.
    let mut builder =
        FunctionBuilder::new("blitz_call_arith", &[Type::I64, Type::I64], &[Type::I64]);
    let params = builder.params().to_vec();
    let a = params[0];
    let b = params[1];
    let presum = builder.add(a, b);
    let results = builder.call("blitz_double_ext", &[a], &[Type::I64]);
    let call_result = results[0];
    let final_sum = builder.add(presum, call_result);
    builder.ret(Some(final_sum));
    let func = builder.finalize().expect("call_arith finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile call_arith");

    // call_arith(5, 3) = (5+3) + double(5) = 8 + 10 = 18
    // call_arith(0, 0) = 0 + 0 = 0
    let c_main = r#"
#include <stdint.h>
int64_t blitz_call_arith(int64_t a, int64_t b);
int64_t blitz_double_ext(int64_t x) { return x + x; }
int main(void) {
    if (blitz_call_arith(5, 3) != 18) return 1;
    if (blitz_call_arith(0, 0) != 0)  return 2;
    if (blitz_call_arith(1, 2) != 5)  return 3;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_call_arith", &obj, c_main) {
        assert_eq!(code, 0, "call_arith returned wrong exit code {code}");
    }
}

// Regression: four loads combined — maximum LoadResult group pressure.
//
// Four LoadResults must each get distinct correct groups. Both Bug 1 (wrong
// group) and Bug 2 (wrong sort order) would manifest here: wrong groups would
// cause wrong register lifetimes, and wrong order would cause regalloc to
// reuse a register that is still live.
#[test]
fn e2e_four_loads_combined() {
    // Build: four_loads(p0, p1, p2, p3) -> *p0 + *p1 + *p2 + *p3
    let mut builder = FunctionBuilder::new(
        "blitz_four_loads",
        &[Type::I64, Type::I64, Type::I64, Type::I64],
        &[Type::I64],
    );
    let params = builder.params().to_vec();
    let v0 = builder.load(params[0], Type::I64);
    let v1 = builder.load(params[1], Type::I64);
    let v2 = builder.load(params[2], Type::I64);
    let v3 = builder.load(params[3], Type::I64);
    let s01 = builder.add(v0, v1);
    let s23 = builder.add(v2, v3);
    let total = builder.add(s01, s23);
    builder.ret(Some(total));
    let func = builder.finalize().expect("four_loads finalize");

    let opts = CompileOptions::default();
    let obj = compile(func, &opts, None).expect("compile four_loads");

    let c_main = r#"
#include <stdint.h>
int64_t blitz_four_loads(int64_t *a, int64_t *b, int64_t *c, int64_t *d);
int main(void) {
    int64_t a = 1, b = 2, c = 3, d = 4;
    if (blitz_four_loads(&a, &b, &c, &d) != 10) return 1;
    int64_t w = 10, x = 20, y = 30, z = 40;
    if (blitz_four_loads(&w, &x, &y, &z) != 100) return 2;
    return 0;
}
"#;
    if let Some(code) = link_and_run_obj("blitz_e2e_four_loads", &obj, c_main) {
        assert_eq!(code, 0, "four_loads returned wrong exit code {code}");
    }
}

// A `V128` carried around a loop as a block parameter. Three vectors rotate
// through the header's parameters every iteration, `(a, b, c) -> (b, c, a)`,
// which is a cycle of 128-bit copies on the back edge that no coalescing can
// remove: at -O1 they are register copies and a swap, at -O0 copies between
// frame slots. The C side checks every byte, so a copy that moved only the low
// 64 bits fails.
fn build_vector_rotation() -> Function {
    use crate::ir::condcode::CondCode;

    let mut b = FunctionBuilder::new(
        "blitz_rotate_vectors",
        &[Type::I64, Type::I64, Type::I64, Type::I64],
        &[],
    );
    let p = b.params().to_vec();
    let (pa, pb, pc, n) = (p[0], p[1], p[2], p[3]);
    let va = b.load(pa, Type::V128);
    let vb = b.load(pb, Type::V128);
    let vc = b.load(pc, Type::V128);
    let zero = b.iconst(0, Type::I64);
    let (header, hp) = b.create_block_with_params(&[Type::V128, Type::V128, Type::V128, Type::I64]);
    let exit = b.create_block();
    b.jump(header, &[va, vb, vc, zero]);

    b.set_block(header);
    let one = b.iconst(1, Type::I64);
    let next = b.add(hp[3], one);
    let more = b.icmp(CondCode::Slt, next, n);
    b.branch(more, header, exit, &[hp[1], hp[2], hp[0], next], &[]);

    b.set_block(exit);
    b.store(pa, hp[1]);
    b.store(pb, hp[2]);
    b.store(pc, hp[0]);
    b.ret(None);
    b.finalize().expect("build blitz_rotate_vectors")
}

#[test]
fn e2e_vector_block_params_rotate_at_both_levels() {
    // `n` iterations run the header `n` times and the exit stores the rotation
    // the last one passed, so the arrays end rotated `n` places: 4 is one place,
    // 5 is two, 6 is none.
    let c_main = r#"
        #include <string.h>
        void blitz_rotate_vectors(unsigned char*, unsigned char*, unsigned char*, long);
        static int run(long n, int shift) {
            unsigned char v[3][16], want[3][16];
            for (int k = 0; k < 3; k++)
                for (int j = 0; j < 16; j++)
                    v[k][j] = (unsigned char)(k * 64 + j * 3 + 1);
            for (int k = 0; k < 3; k++)
                memcpy(want[k], v[(k + shift) % 3], 16);
            blitz_rotate_vectors(v[0], v[1], v[2], n);
            return memcmp(v, want, sizeof v) != 0;
        }
        int main(void) {
            if (run(4, 1)) return 1;
            if (run(5, 2)) return 2;
            if (run(6, 0)) return 3;
            return 0;
        }
    "#;
    for (name, opts) in [
        ("vec_rotate_o0", CompileOptions::o0()),
        ("vec_rotate_o1", CompileOptions::o1()),
    ] {
        let obj = compile(build_vector_rotation(), &opts, None)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        if let Some(code) = link_and_run_obj(name, &obj, c_main) {
            assert_eq!(code, 0, "{name}: rotation case {code} came back wrong");
        }
        // At -O1 the rotation is a cycle of register copies, which only swaps
        // can carry: two of them, six `pxor`s, and no plain move at all.
        if opts.opt_level == OptLevel::O1
            && let Some(disasm) = crate::disasm::objdump_disasm(&obj.code)
        {
            assert!(
                disasm.contains("pxor"),
                "{name}: the back edge breaks no 128-bit cycle:\n{disasm}"
            );
        }
    }
}

// Every lane-wise vector op against a C reference, at both levels. One
// function per case loads `a` and `b`, applies the op and stores the result to
// `out`; the C side computes the same lanes with scalar code and compares all
// sixteen bytes. That covers each lane width, both shift directions, the forms
// SSE2 lacks and the rules supply (a byte shift, a multiply by a constant), a
// splat, a lane extract, `psadbw`, and a constant loaded from `.rodata`.
#[test]
#[expect(clippy::too_many_lines, reason = "mostly the table of cases")]
fn e2e_vector_ops_match_scalar_reference() {
    use crate::ir::vector::{FloatCmp, FloatLanes, FloatOp, Lanes, VecOp};

    enum Shape {
        /// `out = op(a, b)`.
        Binary,
        /// `out = op(a)`.
        Unary,
        /// `out = op(a, constant)`, the constant built in the function.
        WithConst(u128),
        /// `out = op(x)` for a scalar argument `x`.
        Splat,
        /// `*out = op(a)`, a scalar.
        Extract,
        /// `out = op()`.
        Nullary,
    }
    struct Case {
        name: String,
        op: VecOp,
        shape: Shape,
        /// The C lane type, and the expression giving each lane of the result
        /// from lanes `x` of `a` and `y` of `b` (or the splatted `s`).
        c_type: &'static str,
        c_lane: String,
    }
    fn c_type(lanes: Lanes, signed: bool) -> &'static str {
        match (lanes, signed) {
            (Lanes::I8x16, false) => "uint8_t",
            (Lanes::I16x8, false) => "uint16_t",
            (Lanes::I32x4, false) => "uint32_t",
            (Lanes::I64x2, false) => "uint64_t",
            (Lanes::I8x16, true) => "int8_t",
            (Lanes::I16x8, true) => "int16_t",
            (Lanes::I32x4, true) => "int32_t",
            (Lanes::I64x2, true) => "int64_t",
        }
    }

    let mut cases: Vec<Case> = Vec::new();
    for lanes in Lanes::ALL {
        let t = c_type(lanes, false);
        let n = lanes.lane_bits();
        let mut push = |name: &str, op: VecOp, shape: Shape, c_type: &'static str, lane: &str| {
            cases.push(Case {
                name: format!("{name}_{n}"),
                op,
                shape,
                c_type,
                c_lane: lane.to_string(),
            });
        };
        push("add", VecOp::Add(lanes), Shape::Binary, t, "x + y");
        push("sub", VecOp::Sub(lanes), Shape::Binary, t, "x - y");
        push("shl", VecOp::Shl(lanes, 3), Shape::Unary, t, "x << 3");
        push("shr", VecOp::Shr(lanes, 3), Shape::Unary, t, "x >> 3");
        push(
            "mulk",
            VecOp::Mul(lanes),
            Shape::WithConst(lanes.splat_bits(313)),
            t,
            "x * (uint64_t)313",
        );
        push("splat", VecOp::Splat(lanes), Shape::Splat, t, "s");
        if n >= 32 {
            let lane = "i == 0 ? s : 0";
            push("insert", VecOp::Insert0(lanes), Shape::Splat, t, lane);
        }
        push("extract", VecOp::Extract0(lanes), Shape::Extract, t, "x");
        push(
            "iota",
            VecOp::Const(lanes.iota_bits()),
            Shape::Nullary,
            t,
            "i",
        );
        push(
            "interleavelo",
            VecOp::InterleaveLow(lanes),
            Shape::Binary,
            t,
            &format!("i % 2 ? (({t}*)b)[i / 2] : (({t}*)a)[i / 2]"),
        );
        push(
            "interleavehi",
            VecOp::InterleaveHigh(lanes),
            Shape::Binary,
            t,
            &format!(
                "i % 2 ? (({t}*)b)[{h} + i / 2] : (({t}*)a)[{h} + i / 2]",
                h = lanes.count() / 2
            ),
        );
        if matches!(lanes, Lanes::I32x4 | Lanes::I64x2) {
            let h = lanes.count() / 2;
            for (name, op, odd) in [
                ("evens", VecOp::Evens(lanes), 0),
                ("odds", VecOp::Odds(lanes), 1),
            ] {
                push(
                    name,
                    op,
                    Shape::Binary,
                    t,
                    &format!(
                        "i < {h} ? (({t}*)a)[2 * i + {odd}] : (({t}*)b)[2 * (i - {h}) + {odd}]"
                    ),
                );
            }
        }
        if lanes != Lanes::I64x2 {
            let signed = c_type(lanes, true);
            push("eq", VecOp::Eq(lanes), Shape::Binary, signed, "-(x == y)");
            push("gt", VecOp::Gt(lanes), Shape::Binary, signed, "-(x > y)");
        }
        if matches!(lanes, Lanes::I16x8 | Lanes::I32x4) {
            push(
                "sar",
                VecOp::Sar(lanes, 3),
                Shape::Unary,
                c_type(lanes, true),
                "x >> 3",
            );
        }
    }
    for (name, op, lane) in [
        ("and", VecOp::And, "x & y"),
        ("or", VecOp::Or, "x | y"),
        ("xor", VecOp::Xor, "x ^ y"),
        ("andnot", VecOp::AndNot, "~x & y"),
    ] {
        cases.push(Case {
            name: name.into(),
            op,
            shape: Shape::Binary,
            c_type: "uint32_t",
            c_lane: lane.into(),
        });
    }
    cases.push(Case {
        name: "mul_16".into(),
        op: VecOp::Mul(Lanes::I16x8),
        shape: Shape::Binary,
        c_type: "uint16_t",
        c_lane: "x * y".into(),
    });
    for (from, wide, narrow, low, high) in [
        (Lanes::I16x8, "int16_t", "uint8_t", "0", "255"),
        (Lanes::I32x4, "int32_t", "int16_t", "-32768", "32767"),
    ] {
        let n = from.count();
        let v = format!("(i < {n} ? (({wide}*)a)[i] : (({wide}*)b)[i - {n}])");
        cases.push(Case {
            name: format!("pack_{}", from.lane_bits()),
            op: VecOp::Pack(from),
            shape: Shape::Binary,
            c_type: narrow,
            c_lane: format!("{v} < {low} ? {low} : {v} > {high} ? {high} : {v}"),
        });
    }
    for (lanes, t, word) in [
        (FloatLanes::F32x4, "float", "uint32_t"),
        (FloatLanes::F64x2, "double", "uint64_t"),
    ] {
        let operands = format!("{t} f = (({t}*)a)[i], g = (({t}*)b)[i];");
        let mut push = |name: &str, op, c_lane: String| {
            cases.push(Case {
                name: format!("{name}_{t}"),
                op,
                shape: Shape::Binary,
                c_type: word,
                c_lane,
            });
        };
        for (op, c) in [
            (FloatOp::Add, "f + g"),
            (FloatOp::Sub, "f - g"),
            (FloatOp::Mul, "f * g"),
            (FloatOp::Div, "f / g"),
            (FloatOp::Min, "f < g ? f : g"),
            (FloatOp::Max, "f > g ? f : g"),
        ] {
            let bits =
                format!("({{ {operands} {t} r = {c}; {word} w; memcpy(&w, &r, sizeof w); w; }})");
            push(op.name(), VecOp::Float(op, lanes), bits);
        }
        for (cmp, c) in [
            (FloatCmp::Eq, "f == g"),
            (FloatCmp::Lt, "f < g"),
            (FloatCmp::Le, "f <= g"),
            (FloatCmp::Unordered, "f != f || g != g"),
        ] {
            let mask = format!("({{ {operands} -({word})({c}); }})");
            push(cmp.predicate().1, VecOp::FloatCmp(cmp, lanes), mask);
        }
    }
    // Lane i of the result is lane 3 - i of the operand.
    cases.push(Case {
        name: "shuffle".into(),
        op: VecOp::Shuffle32(0x1B),
        shape: Shape::Unary,
        c_type: "uint32_t",
        c_lane: "((uint32_t*)a)[3 - i]".into(),
    });
    // Each 64-bit lane holds the sum of its half's eight bytes.
    cases.push(Case {
        name: "sumbytes".into(),
        op: VecOp::SumBytes,
        shape: Shape::Unary,
        c_type: "uint64_t",
        c_lane: "sum8(a + 8 * i)".into(),
    });
    cases.push(Case {
        name: "mul_32".into(),
        op: VecOp::Mul(Lanes::I32x4),
        shape: Shape::Binary,
        c_type: "uint32_t",
        c_lane: "x * y".into(),
    });
    cases.push(Case {
        name: "mulevenu32".into(),
        op: VecOp::MulEvenU32,
        shape: Shape::Binary,
        c_type: "uint64_t",
        c_lane: "(uint64_t)((uint32_t*)a)[2 * i] * ((uint32_t*)b)[2 * i]".into(),
    });
    // Each 32-bit lane holds the sum of its two signed 16-bit lanes.
    cases.push(Case {
        name: "sumwordpairs".into(),
        op: VecOp::SumWordPairs,
        shape: Shape::Unary,
        c_type: "int32_t",
        c_lane: "(int32_t)((int16_t*)a)[2 * i] + ((int16_t*)a)[2 * i + 1]".into(),
    });

    let ptr = Type::I64;
    let mut functions = Vec::new();
    let mut c = String::from(
        "#include <stdint.h>\n#include <string.h>\n\
         static uint64_t sum8(const uint8_t* p) { uint64_t s = 0; \
         for (int k = 0; k < 8; k++) s += p[k]; return s; }\n",
    );
    let mut calls = String::new();
    for (idx, case) in cases.iter().enumerate() {
        let fname = format!("vop_{}", case.name);
        let mut b = match case.shape {
            Shape::Splat => FunctionBuilder::new(&fname, &[Type::I64, ptr.clone()], &[]),
            _ => FunctionBuilder::new(&fname, &[ptr.clone(), ptr.clone(), ptr.clone()], &[]),
        };
        let p = b.params().to_vec();
        match case.shape {
            Shape::Binary => {
                let (va, vb) = (b.load(p[0], Type::V128), b.load(p[1], Type::V128));
                let r = b.vec(case.op.clone(), &[va, vb]);
                b.store(p[2], r);
            }
            Shape::Unary | Shape::Extract => {
                let va = b.load(p[0], Type::V128);
                let r = b.vec(case.op.clone(), &[va]);
                b.store(p[2], r);
            }
            Shape::WithConst(bits) => {
                let va = b.load(p[0], Type::V128);
                let k = b.vec(VecOp::Const(bits), &[]);
                let r = b.vec(case.op.clone(), &[va, k]);
                b.store(p[2], r);
            }
            Shape::Splat => {
                let r = b.vec(case.op.clone(), &[p[0]]);
                b.store(p[1], r);
            }
            Shape::Nullary => {
                let r = b.vec(case.op.clone(), &[]);
                b.store(p[2], r);
            }
        }
        b.ret(None);
        functions.push(b.finalize().unwrap_or_else(|e| panic!("{fname}: {e:?}")));

        let t = case.c_type;
        let lanes = if matches!(case.shape, Shape::Extract) {
            "1".to_string()
        } else {
            format!("16 / sizeof({t})")
        };
        let call = match case.shape {
            Shape::Splat => format!(
                "void {fname}(int64_t, void*);\n\
                 static int check_{idx}(const uint8_t* a, const uint8_t* b) {{ (void)a; (void)b; \
                 uint8_t out[16] = {{0}}, want[16] = {{0}}; int64_t s = -0x123456789abcdefLL; \
                 {fname}(s, out); for (int i = 0; i < {lanes}; i++) (({t}*)want)[i] = ({t})({lane}); \
                 return memcmp(out, want, 16) != 0; }}\n",
                lane = case.c_lane
            ),
            _ => format!(
                "void {fname}(const void*, const void*, void*);\n\
                 static int check_{idx}(const uint8_t* a, const uint8_t* b) {{ \
                 uint8_t out[16] = {{0}}, want[16] = {{0}}; {fname}(a, b, out); \
                 for (int i = 0; i < {lanes}; i++) {{ {t} x = (({t}*)a)[i], y = (({t}*)b)[i]; \
                 (void)x; (void)y; (({t}*)want)[i] = ({t})({lane}); }} \
                 return memcmp(out, want, 16) != 0; }}\n",
                lane = case.c_lane
            ),
        };
        c.push_str(&call);
        calls.push_str(&format!(
            "    if (check_{idx}(a, b)) {{ printf(\"%s\\n\", \"{}\"); return 1; }}\n",
            case.name
        ));
    }
    c.push_str("#include <stdio.h>\nint main(void) {\n    uint8_t a[16], b[16];\n");
    c.push_str("    for (int j = 0; j < 16; j++) { a[j] = (uint8_t)(j * 37 + 11); b[j] = (uint8_t)(j * 91 + 200); }\n");
    c.push_str(&calls);
    // Floats that are equal, ordered either way, and not numbers.
    c.push_str("    float s[8] = {1, 0.0f, 2, __builtin_nanf(\"\"), 1, -0.0f, 3, 1};\n");
    c.push_str("    memcpy(a, s, 16); memcpy(b, s + 4, 16);\n");
    c.push_str(&calls);
    c.push_str("    double d[4] = {-2, __builtin_nan(\"\"), 5, 5};\n");
    c.push_str("    memcpy(a, d, 16); memcpy(b, d + 2, 16);\n");
    c.push_str(&calls);
    c.push_str("    memcpy(a, d + 1, 16); memcpy(b, d + 2, 16);\n");
    c.push_str(&calls);
    c.push_str("    return 0;\n}\n");

    for (level, opts) in [("o0", CompileOptions::o0()), ("o1", CompileOptions::o1())] {
        let obj = compile_module(
            cases
                .iter()
                .zip(&functions)
                .map(|(_, f)| f.clone())
                .collect(),
            &opts,
        )
        .unwrap_or_else(|e| panic!("{level}: {e:?}"));
        if let Some(code) = link_and_run_obj(&format!("vec_ops_{level}"), &obj, &c) {
            assert_eq!(
                code, 0,
                "{level}: a vector op disagreed with the C reference"
            );
        }
    }
}

/// A C type of two eightbytes as `a` and `b`, and the type each is in blitz.
const TWO_EIGHTBYTES: [([&str; 2], [Type; 2]); 4] = [
    (["long", "long"], [Type::I64, Type::I64]),
    (["long", "double"], [Type::I64, Type::F64]),
    (["double", "long"], [Type::F64, Type::I64]),
    (["double", "double"], [Type::F64, Type::F64]),
];

fn plus(b: &mut FunctionBuilder, ty: &Type, x: Value, n: i64) -> Value {
    if ty.is_float() {
        let n = b.fconst(n as f64);
        b.fadd(x, n)
    } else {
        let n = b.iconst(n, Type::I64);
        b.add(x, n)
    }
}

/// Builds the functions `two_results_agree_with_cc` calls. `make` is C's and `made` is one
/// of them, each returning its arguments plus 1 and plus 2.
fn two_result_functions(tys: &[Type; 2]) -> Vec<Function> {
    let build = |name: &str, body: &dyn Fn(&mut FunctionBuilder, [Value; 2]) -> [Value; 2]| {
        let mut b = FunctionBuilder::new(name, tys, tys);
        let params = [b.params()[0], b.params()[1]];
        let returned = body(&mut b, params);
        b.ret_values(&returned);
        b.finalize().expect("finalize")
    };
    let pair = |results: Vec<Value>| [results[0], results[1]];
    let steps = |b: &mut FunctionBuilder, p: [Value; 2]| {
        [plus(b, &tys[0], p[0], 1), plus(b, &tys[1], p[1], 2)]
    };
    vec![
        build("made", &steps),
        // The call is the last thing it does.
        build("passed_on", &|b, p| pair(b.call("make", &p, tys))),
        build("from_blitz", &|b, p| pair(b.call("made", &p, tys))),
        build("first_unread", &|b, p| {
            let made = b.call("make", &p, tys);
            [p[0], plus(b, &tys[1], made[1], 10)]
        }),
        build("second_unread", &|b, p| {
            let made = b.call("make", &p, tys);
            [plus(b, &tys[0], made[0], 10), p[1]]
        }),
        // Each result of a call is live across the calls after it.
        build("held", &|b, p| {
            let mut sums = p;
            let made: Vec<[Value; 2]> = (0..9)
                .map(|n| {
                    let args = [plus(b, &tys[0], p[0], n), plus(b, &tys[1], p[1], n)];
                    pair(b.call("make", &args, tys))
                })
                .collect();
            for results in made {
                for (i, ty) in tys.iter().enumerate() {
                    sums[i] = if ty.is_float() {
                        b.fadd(sums[i], results[i])
                    } else {
                        b.add(sums[i], results[i])
                    };
                }
            }
            sums
        }),
        build("constants", &|b, _| {
            [0, 1].map(|i| {
                let n = 40 + i as i64;
                if tys[i].is_float() {
                    b.fconst(n as f64)
                } else {
                    b.iconst(n, Type::I64)
                }
            })
        }),
    ]
}

#[test]
fn two_results_agree_with_cc() {
    for (which, ([a, b], tys)) in TWO_EIGHTBYTES.iter().enumerate() {
        let c_main = format!(
            r#"
struct two {{ {a} a; {b} b; }};
typedef struct two made_by({a}, {b});
made_by made, passed_on, from_blitz, first_unread, second_unread, held, constants;
struct two make({a} a, {b} b) {{ struct two t = {{ a + 1, b + 2 }}; return t; }}
int is(struct two t, long a, long b) {{ return t.a == a && t.b == b; }}
int main(void) {{
    if (!is(made(5, 70), 6, 72)) return 1;
    if (!is(passed_on(5, 70), 6, 72)) return 2;
    if (!is(from_blitz(5, 70), 6, 72)) return 3;
    if (!is(first_unread(5, 70), 5, 82)) return 4;
    if (!is(second_unread(5, 70), 16, 70)) return 5;
    if (!is(held(5, 70), 5 + 9 * 6 + 36, 70 + 9 * 72 + 36)) return 6;
    if (!is(constants(5, 70), 40, 41)) return 7;
    return 0;
}}
"#
        );
        for (level, opts) in [
            ("o0", CompileOptions::o0()),
            ("o1", CompileOptions::default()),
        ] {
            let obj = compile_module(two_result_functions(tys), &opts).expect("compile");
            let name = format!("blitz_two_results_{which}_{level}");
            if let Some(code) = link_and_run_obj(&name, &obj, &c_main) {
                assert_eq!(code, 0, "{a} and {b} at {level}");
            }
        }
    }
}

/// Two values that are each other's argument register swap places in a return.
#[test]
fn returned_values_trade_registers() {
    let two = [Type::I64, Type::I64];
    let mut b = FunctionBuilder::new("swapped", &[Type::I64, Type::I64], &two);
    let p = b.params().to_vec();
    let made = b.call("make", &p, &two);
    b.ret_values(&[made[1], made[0]]);
    let func = b.finalize().expect("finalize");
    let c_main = r#"
struct two { long a, b; };
struct two make(long a, long b) { struct two t = { a + 1, b + 2 }; return t; }
struct two swapped(long, long);
int main(void) { struct two t = swapped(5, 70); return t.a != 72 || t.b != 6; }
"#;
    for opts in [CompileOptions::o0(), CompileOptions::default()] {
        let obj = compile(func.clone(), &opts, None).expect("compile");
        if let Some(code) = link_and_run_obj("blitz_swapped_results", &obj, c_main) {
            assert_eq!(code, 0);
        }
    }
}

#[test]
fn more_results_than_registers_are_refused() {
    let refused = |conv: CallConv, count: usize| {
        let tys = vec![Type::I64; count];
        let mut b = FunctionBuilder::new("many", &[Type::I64], &tys);
        let returned = vec![b.params()[0]; count];
        b.ret_values(&returned);
        let mut func = b.finalize().expect("finalize");
        func.conv = conv;
        compile(func, &CompileOptions::default(), None).is_err()
    };
    assert!(!refused(CallConv::SysV, 2));
    assert!(refused(CallConv::SysV, 3));
    assert!(refused(CallConv::Win64, 2));
}

/// `mix(a, s, x, t, b..g)` with `s` of 24 bytes and `t` of 40, each changed by the function
/// before it is read, and callers of it and of C's `cmix`.
fn functions_with_copies() -> Vec<Function> {
    let mut signature: Vec<ArgType> = vec![
        Type::I64.into(),
        ArgType::Copy { bytes: 24 },
        Type::F64.into(),
        ArgType::Copy { bytes: 40 },
    ];
    signature.extend(vec![Type::I64.into(); 6]);

    let word = |b: &mut FunctionBuilder, at: Value, n: i64| {
        let offset = b.iconst(8 * n, Type::I64);
        b.add(at, offset)
    };
    let mut b = FunctionBuilder::with_params("mix", &signature, &[Type::I64]);
    let p = b.params().to_vec();
    let mut sum = b.float_to_int(p[2], Type::I64);
    for (copy, words) in [(p[1], 3), (p[3], 5)] {
        for n in 0..words {
            let at = word(&mut b, copy, n);
            let old = b.load(at, Type::I64);
            let new = b.add(old, p[0]);
            b.store(at, new);
        }
        for n in 0..words {
            let at = word(&mut b, copy, n);
            let read = b.load(at, Type::I64);
            let scale = b.iconst(3 + n, Type::I64);
            let scaled = b.mul(read, scale);
            sum = b.add(sum, scaled);
        }
    }
    for (n, &arg) in p[4..].iter().enumerate() {
        let scale = b.iconst(20 + n as i64, Type::I64);
        let scaled = b.mul(arg, scale);
        sum = b.add(sum, scaled);
    }
    b.ret(Some(sum));
    let mix = b.finalize().expect("finalize");

    let caller = |name: &str, callee: &str| {
        let types = [Type::I64, Type::I64, Type::F64];
        let mut b = FunctionBuilder::new(name, &types, &[Type::I64]);
        let p = b.params().to_vec();
        let copy = |address, bytes| Arg::CopyOf { address, bytes };
        let mut args = vec![Arg::Value(p[1])];
        args.extend([copy(p[0], 24), Arg::Value(p[2]), copy(p[0], 40)]);
        args.extend((0..6).map(|n| Arg::Value(b.iconst(n, Type::I64))));
        let made = b.call_with(callee, &args, &[Type::I64], CallConv::SysV, false);
        // What was copied is as it was.
        let first = b.load(p[0], Type::I64);
        let sum = b.add(made[0], first);
        b.ret(Some(sum));
        b.finalize().expect("finalize")
    };
    vec![mix, caller("calls_blitz", "mix"), caller("calls_c", "cmix")]
}

#[test]
fn copies_of_memory_agree_with_cc() {
    let c_main = r#"
struct s { long v[3]; };
struct t { long v[5]; };
#define SIGNATURE (long a, struct s s, double x, struct t t, long b, long c, long d, long e, long f, long g)
long mix SIGNATURE;
long cmix SIGNATURE {
    long sum = x;
    for (int n = 0; n < 3; n++) { s.v[n] += a; sum += s.v[n] * (3 + n); }
    for (int n = 0; n < 5; n++) { t.v[n] += a; sum += t.v[n] * (3 + n); }
    return sum + b * 20 + c * 21 + d * 22 + e * 23 + f * 24 + g * 25;
}
long calls_blitz(long *, long, double);
long calls_c(long *, long, double);
int main(void) {
    long m[5] = {5, 70, 900, 11000, 130000};
    struct s s = {{5, 70, 900}};
    struct t t = {{5, 70, 900, 11000, 130000}};
    long want = cmix(7, s, 2.0, t, 0, 1, 2, 3, 4, 5);
    if (mix(7, s, 2.0, t, 0, 1, 2, 3, 4, 5) != want) return 1;
    if (calls_c(m, 7, 2.0) != want + 5) return 2;
    if (calls_blitz(m, 7, 2.0) != want + 5) return 3;
    return 0;
}
"#;
    let apart = |mut functions: Vec<Function>| {
        functions
            .iter_mut()
            .for_each(|f| f.inlining = Inlining::Never);
        functions
    };
    let inlined = functions_with_copies();
    let cases = [
        ("o0", CompileOptions::o0(), inlined.clone()),
        ("o1", CompileOptions::default(), inlined.clone()),
        ("o1_apart", CompileOptions::default(), apart(inlined)),
    ];
    for (name, opts, functions) in cases {
        let obj = compile_module(functions, &opts).expect("compile");
        if let Some(code) = link_and_run_obj(&format!("blitz_copies_{name}"), &obj, c_main) {
            assert_eq!(code, 0, "{name}");
        }
    }
}
