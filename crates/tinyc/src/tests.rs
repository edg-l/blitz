use std::io::Write;
use std::process::Command;

use blitzgen::compile::CompileOptions;

use super::*;

const TARGET: codegen::Target = codegen::Target {
    sse: true,
    pic: false,
};

/// Compile TinyC source and return disassembly of all functions.
#[allow(dead_code)]
fn compile_and_disasm(src: &str) -> String {
    let obj = compile_to_object(src).expect("compile failed");
    let mut out = String::new();
    for func_info in &obj.functions {
        let code = &obj.code[func_info.offset..func_info.offset + func_info.size];
        if let Some(disasm) = blitzgen::disasm::objdump_disasm(code) {
            out.push_str(&format!(
                "=== {} ({} bytes) ===\n",
                func_info.name, func_info.size
            ));
            out.push_str(&disasm);
            out.push('\n');
        } else {
            out.push_str(&format!(
                "=== {} ({} bytes) === (objdump unavailable)\n",
                func_info.name, func_info.size
            ));
        }
    }
    out
}

fn compile_and_run(src: &str) -> Option<i32> {
    let obj_bytes = compile_source(src).expect("compile_source failed");

    // Use a unique suffix per invocation to avoid conflicts in parallel tests.
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let suffix = format!(
        "{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let tmp_dir = std::env::temp_dir();
    let obj_path = tmp_dir.join(format!("tinyc_test_{suffix}.o"));
    let bin_path = tmp_dir.join(format!("tinyc_test_bin_{suffix}"));

    // Write tinyc object file
    {
        let mut f = std::fs::File::create(&obj_path).expect("create obj file");
        f.write_all(&obj_bytes).expect("write obj bytes");
    }

    // Link (tries ld directly, falls back to cc)
    super::link::link(
        std::slice::from_ref(&obj_path),
        &bin_path,
        link::Output::Program,
    )
    .expect("linking failed");

    // Run the binary and capture exit code
    let status = Command::new(&bin_path).status().expect("run binary failed");

    // Clean up
    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&bin_path);

    status.code()
}

#[test]
fn test_exit42() {
    assert_eq!(compile_and_run("int main() { return 42; }"), Some(42));
}

#[test]
fn test_arithmetic() {
    // 3 + 4 * 2 = 11 (precedence: * before +)
    assert_eq!(
        compile_and_run("int main() { return 3 + 4 * 2; }"),
        Some(11)
    );
}

#[test]
fn test_if_else() {
    let src = "int main() {
            int x = 10;
            if (x > 5) {
                return 1;
            } else {
                return 0;
            }
        }";
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_while_sum() {
    let src = "int main() {
            int sum = 0;
            int i = 1;
            while (i <= 10) {
                sum = sum + i;
                i = i + 1;
            }
            return sum;
        }";
    assert_eq!(compile_and_run(src), Some(55));
}

#[test]
fn test_fib() {
    let src = "
        int fib(int n) {
            if (n <= 1) {
                return n;
            }
            return fib(n - 1) + fib(n - 2);
        }
        int main() {
            return fib(10);
        }";
    assert_eq!(compile_and_run(src), Some(55));
}

#[test]
fn test_gcd() {
    let src = "
        int gcd(int a, int b) {
            while (b != 0) {
                int t = b;
                b = a % b;
                a = t;
            }
            return a;
        }
        int main() {
            return gcd(48, 18);
        }";
    assert_eq!(compile_and_run(src), Some(6));
}

#[test]
fn test_nested_if() {
    let src = "int main() {
            int x = 3;
            int y = 7;
            if (x < y) {
                if (y > 5) {
                    return 2;
                } else {
                    return 1;
                }
            } else {
                return 0;
            }
        }";
    assert_eq!(compile_and_run(src), Some(2));
}

#[test]
fn test_unary_ops() {
    let src = "int main() {
            int x = 5;
            int neg = -x;
            int notx = !x;
            return neg + notx + 10;
        }";
    // neg = -5, notx = 0 (5 != 0), result = -5 + 0 + 10 = 5
    assert_eq!(compile_and_run(src), Some(5));
}

#[test]
fn test_comparison_as_value() {
    let src = "int main() {
            int a = 3;
            int b = 5;
            int c = a < b;
            return c;
        }";
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_multiple_functions() {
    let src = "
        int add(int a, int b) {
            return a + b;
        }
        int mul(int a, int b) {
            return a * b;
        }
        int main() {
            return add(3, 4) + mul(2, 5);
        }";
    // 7 + 10 = 17
    assert_eq!(compile_and_run(src), Some(17));
}

// Division regression tests — verify native IDIV is correct.

#[test]
fn test_div_basic() {
    // 17 / 3 = 5
    assert_eq!(compile_and_run("int main() { return 17 / 3; }"), Some(5));
}

#[test]
fn test_mod_basic() {
    // 17 % 3 = 2
    assert_eq!(compile_and_run("int main() { return 17 % 3; }"), Some(2));
}

#[test]
fn test_div_negative() {
    // -7 / 2 = -3 (signed truncation toward zero); exit code is (-3) & 0xFF = 253
    assert_eq!(compile_and_run("int main() { return -7 / 2; }"), Some(253));
}

#[test]
fn test_mod_negative() {
    // -7 % 2 = -1 (sign follows dividend); -1 + 10 = 9 to keep exit code positive
    assert_eq!(
        compile_and_run("int main() { int x = -7; int y = 2; return (x % y) + 10; }"),
        Some(9)
    );
}

#[test]
fn test_div_100_7() {
    // 100 / 7 = 14
    assert_eq!(compile_and_run("int main() { return 100 / 7; }"), Some(14));
}

#[test]
fn test_mod_100_7() {
    // 100 % 7 = 2
    assert_eq!(compile_and_run("int main() { return 100 % 7; }"), Some(2));
}

// ── Multiple integer type tests ─────────────────────────────────

#[test]
fn test_char_widening() {
    let src = "int main() { char c = 42; int x = c; return x; }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_int_to_long_widening() {
    let src = "int main() { int x = 5; long y = x; return (int)y; }";
    assert_eq!(compile_and_run(src), Some(5));
}

#[test]
fn test_long_to_char_narrowing() {
    // 300 & 0xFF = 44, positive in i8
    let src = "int main() { long x = 300; char c = x; return c; }";
    assert_eq!(compile_and_run(src), Some(44));
}

#[test]
fn test_int_neg1_to_char() {
    // -1 truncated to i8 = 0xFF, exit code 255
    let src = "int main() { int x = -1; char c = x; return c; }";
    assert_eq!(compile_and_run(src), Some(255));
}

#[test]
fn test_sizeof_types() {
    assert_eq!(
        compile_and_run("int main() { return sizeof(char); }"),
        Some(1)
    );
    assert_eq!(
        compile_and_run("int main() { return sizeof(short); }"),
        Some(2)
    );
    assert_eq!(
        compile_and_run("int main() { return sizeof(int); }"),
        Some(4)
    );
    assert_eq!(
        compile_and_run("int main() { return sizeof(long); }"),
        Some(8)
    );
}

#[test]
fn test_void_function() {
    let src = "void noop() { return; } int main() { noop(); return 0; }";
    assert_eq!(compile_and_run(src), Some(0));
}

#[test]
fn test_integer_promotion() {
    // char + char promotes to int, avoids i8 overflow
    let src = "int main() { char a = 100; char b = 100; return a + b; }";
    assert_eq!(compile_and_run(src), Some(200));
}

#[test]
fn test_explicit_cast() {
    let src = "int main() { int x = 1000; char c = (char)x; return c; }";
    // 1000 & 0xFF = 232, sign-extend i8: -24, exit code 232
    assert_eq!(compile_and_run(src), Some(232));
}

#[test]
fn test_cast_widening() {
    let src = "int main() { char c = 65; int x = (int)c; return x; }";
    assert_eq!(compile_and_run(src), Some(65));
}

#[test]
fn test_bitwise_and() {
    let src = "int main() { int x = 255; int y = 15; return x & y; }";
    assert_eq!(compile_and_run(src), Some(15));
}

#[test]
fn test_bitwise_or() {
    let src = "int main() { int x = 240; int y = 15; return x | y; }";
    assert_eq!(compile_and_run(src), Some(255));
}

#[test]
fn test_bitwise_xor() {
    let src = "int main() { int x = 255; int y = 15; return x ^ y; }";
    assert_eq!(compile_and_run(src), Some(240));
}

#[test]
fn test_shift_left() {
    let src = "int main() { int x = 1; int y = 4; return x << y; }";
    assert_eq!(compile_and_run(src), Some(16));
}

#[test]
fn test_shift_right() {
    let src = "int main() { int x = 256; int y = 4; return x >> y; }";
    assert_eq!(compile_and_run(src), Some(16));
}

#[test]
fn test_bitwise_not() {
    let src = "int main() { int x = 255; int mask = 255; return ~x & mask; }";
    assert_eq!(compile_and_run(src), Some(0));
}

#[test]
fn test_mixed_type_arithmetic() {
    // int * long -> long, cast back to int
    let src = "int main() { int a = 5; long b = 10; return (int)(a * b); }";
    assert_eq!(compile_and_run(src), Some(50));
}

#[test]
fn test_char_in_arithmetic() {
    let src = "int main() { char c = 10; return c * c; }";
    assert_eq!(compile_and_run(src), Some(100));
}

#[test]
fn test_multi_type_expression() {
    let src = "int main() { char a = 2; short b = 3; int c = 4; long d = 5; return (int)(a + b + c + d); }";
    assert_eq!(compile_and_run(src), Some(14));
}

#[test]
fn test_void_implicit_return() {
    // void function without explicit return
    let src = "void nothing() { } int main() { nothing(); return 7; }";
    assert_eq!(compile_and_run(src), Some(7));
}

#[test]
fn test_short_variable() {
    let src = "int main() { short s = 100; return s; }";
    assert_eq!(compile_and_run(src), Some(100));
}

#[test]
fn test_long_variable() {
    let src = "int main() { long x = 42; return (int)x; }";
    assert_eq!(compile_and_run(src), Some(42));
}

// ── Sub-64-bit type e2e tests ──────────────────────────────────

#[test]
fn test_char_arithmetic() {
    // char addition with small values that fit in i8
    let src = "int main() { char a = 10; char b = 20; return a + b; }";
    assert_eq!(compile_and_run(src), Some(30));
}

#[test]
fn test_char_subtraction() {
    let src = "int main() { char a = 50; char b = 20; return a - b; }";
    assert_eq!(compile_and_run(src), Some(30));
}

#[test]
fn test_char_multiply() {
    let src = "int main() { char a = 6; char b = 7; return a * b; }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_short_arithmetic() {
    // 100 + 50 = 150, fits in exit code range
    let src = "int main() { short a = 100; short b = 50; return a + b; }";
    assert_eq!(compile_and_run(src), Some(150));
}

#[test]
fn test_short_subtraction() {
    let src = "int main() { short a = 500; short b = 200; return (int)(a - b); }";
    // 300 fits in exit code range if we cast to int
    // Actually exit codes are mod 256, so return (a-b) & 0xFF
    // Let's keep it simple: 300 & 0xFF = 44
    // Better: use a value that fits in 0..255
    assert_eq!(compile_and_run(src), Some(44));
}

#[test]
fn test_short_multiply() {
    let src = "int main() { short a = 12; short b = 10; return a * b; }";
    // 120 fits in exit code
    assert_eq!(compile_and_run(src), Some(120));
}

#[test]
fn test_int_division() {
    let src = "int main() { int a = 100; int b = 7; return a / b; }";
    assert_eq!(compile_and_run(src), Some(14));
}

#[test]
fn test_int_modulo() {
    let src = "int main() { int a = 100; int b = 7; return a % b; }";
    assert_eq!(compile_and_run(src), Some(2));
}

#[test]
fn test_int_division_negative() {
    // -7 / 2 = -3 (truncation toward zero); exit code: (-3) & 0xFF = 253
    let src = "int main() { int a = -7; int b = 2; return a / b; }";
    assert_eq!(compile_and_run(src), Some(253));
}

// ── Pointer codegen e2e tests ────────────────────────────────

#[test]
fn test_pointer_addr_deref() {
    // int x = 42; int *p = &x; return *p; -> 42
    let src = "int main() { int x = 42; int *p = &x; return *p; }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_pointer_write_through() {
    // int x = 10; int *p = &x; *p = 20; return x; -> 20
    let src = "int main() { int x = 10; int *p = &x; *p = 20; return x; }";
    assert_eq!(compile_and_run(src), Some(20));
}

#[test]
fn test_pointer_addr_of_return() {
    // Simplest case: take address and immediately return original var
    let src = "int main() { int x = 42; int *p = &x; return x; }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_stack_slot_basic() {
    let src = "int main() { int x = 7; int *p = &x; return x; }";
    assert_eq!(compile_and_run(src), Some(7));
}

#[test]
fn test_pointer_syntax_parse() {
    let cases = [
        "int main() { int *p = 0; return 0; }",
        "int main() { int **pp = 0; return 0; }",
        "int main() { int *p = 0; *p = 5; return 0; }",
        "int main() { int *p = 0; p[0] = 5; return 0; }",
        "int main() { int *p = 0; int x = *p; return 0; }",
        "int main() { int *p = 0; int x = p[2]; return 0; }",
        "int main() { int x = 0; int *p = &x; return 0; }",
    ];
    for src in cases {
        let tokens = crate::lexer::tokenize(src).unwrap();
        crate::parser::Parser::parse(tokens)
            .unwrap_or_else(|e| panic!("failed to parse '{src}': {e:?}"));
    }
}

// ── Pointer arithmetic, comparison, indexing, NULL ──────────

#[test]
fn test_pointer_add_stride() {
    // Verify pointer + 1 advances by sizeof(int) = 4 bytes.
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                long a = (long)p;
                long b = (long)(p + 1);
                return (int)(b - a);
            }
        "#;
    assert_eq!(compile_and_run(src), Some(4));
}

#[test]
fn test_pointer_add_n_stride() {
    // Verify pointer + 3 advances by 3 * sizeof(int) = 12 bytes.
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                long a = (long)p;
                long b = (long)(p + 3);
                return (int)(b - a);
            }
        "#;
    assert_eq!(compile_and_run(src), Some(12));
}

#[test]
fn test_pointer_sub_stride() {
    // Verify pointer - 1 goes back by sizeof(int) = 4 bytes.
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                long a = (long)p;
                long b = (long)(p - 1);
                return (int)(a - b);
            }
        "#;
    assert_eq!(compile_and_run(src), Some(4));
}

#[test]
fn test_pointer_add_eq() {
    // p + 0 should equal p.
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                return p == p + 0;
            }
        "#;
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_pointer_add_ne() {
    // p + 1 should not equal p.
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                return p != p + 1;
            }
        "#;
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_integer_plus_pointer_commutative() {
    // Commutative: 2 + p should produce the same address as p + 2.
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                return (p + 2) == (2 + p);
            }
        "#;
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_null_comparison() {
    let src = "int main() { int *p = 0; return p == 0; }";
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_null_ne_comparison() {
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                return p != 0;
            }
        "#;
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_pointer_comparison_lt() {
    // p < p + 1 should be true (unsigned comparison).
    let src = r#"
            int main() {
                int x = 1;
                int *p = &x;
                int *q = p + 1;
                return p < q;
            }
        "#;
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_void_ptr_arithmetic_error() {
    let src = "int main() { void *p = 0; return *(p + 1); }";
    let result = compile_source(src);
    assert!(result.is_err());
}

#[test]
fn test_char_pointer_stride() {
    // char* + 1 should advance by 1 byte.
    let src = r#"
            int main() {
                int x = 1;
                char *p = (char *)&x;
                long a = (long)p;
                long b = (long)(p + 1);
                return (int)(b - a);
            }
        "#;
    assert_eq!(compile_and_run(src), Some(1));
}

// ── Pointer function params, return values, and casts ──────

#[test]
fn test_pointer_function_param() {
    // Pointer parameter: set() receives a pointer and writes through it.
    // The caller (helper) takes &x and calls set, then returns x.
    // NOTE: tests with address-taken vars + calls in the same function
    // hit a known backend limitation (call clobbers not modeled).
    // This test verifies the pointer param codegen in set() itself.
    let src = "
        void set(int *p, int v) { *p = v; }
        int main() {
            int x = 0;
            int *p = &x;
            *p = 42;
            return x;
        }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_pointer_param_deref_read() {
    // Verify a function can receive a pointer param and read through it.
    let src = "
        int get(int *p) { return *p; }
        int main() { return get((int *)0); }
        ";
    // This will segfault reading from NULL, but tests that get() compiles.
    // Instead use a test that verifies the codegen compiles correctly:
    let tokens = crate::lexer::tokenize(src).unwrap();
    let program = crate::parser::Parser::parse(tokens).unwrap();
    crate::codegen::Codegen::generate(program, crate::codegen::Variables::Undescribed, TARGET)
        .unwrap();
}

#[test]
fn test_pointer_return_type() {
    // Verify function returning pointer type compiles correctly.
    let src = "
        int *identity(int *p) { return p; }
        int main() { return 0; }
        ";
    let tokens = crate::lexer::tokenize(src).unwrap();
    let program = crate::parser::Parser::parse(tokens).unwrap();
    let cg =
        crate::codegen::Codegen::generate(program, crate::codegen::Variables::Undescribed, TARGET)
            .unwrap();
    // Verify identity function was compiled (has 2 functions)
    assert_eq!(cg.functions.len(), 2);
}

#[test]
fn test_pointer_cast_void_roundtrip() {
    let src = "
        int main() {
            int x = 42;
            void *p = (void *)&x;
            int *q = (int *)p;
            return *q;
        }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_pointer_cast_int_to_ptr() {
    let src = "
        int main() {
            int *p = (int *)0;
            long addr = (long)p;
            return (int)addr;
        }";
    assert_eq!(compile_and_run(src), Some(0));
}

#[test]
fn test_pointer_cast_between_types() {
    // Verify pointer-to-pointer casts compile and produce the same address.
    let src = "
        int main() {
            int x = 42;
            int *ip = &x;
            void *vp = (void *)ip;
            int *ip2 = (int *)vp;
            return *ip2;
        }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_pointer_param_write_through() {
    // Verify codegen for function that writes through pointer param.
    let src = "
        void swap(int *a, int *b) {
            int tmp = *a;
            *a = *b;
            *b = tmp;
        }
        int main() { return 0; }
        ";
    let tokens = crate::lexer::tokenize(src).unwrap();
    let program = crate::parser::Parser::parse(tokens).unwrap();
    let cg =
        crate::codegen::Codegen::generate(program, crate::codegen::Variables::Undescribed, TARGET)
            .unwrap();
    assert_eq!(cg.functions.len(), 2);
}

#[test]
fn test_pointer_type_parse_in_signatures() {
    let cases = [
        "void foo(int *p) { } int main() { return 0; }",
        "int *bar() { return (int *)0; } int main() { return 0; }",
        "void baz(int **pp) { } int main() { return 0; }",
        "int main() { int x = 1; void *p = (void *)&x; return 0; }",
        "int main() { int x = 1; char *p = (char *)&x; return 0; }",
    ];
    for src in cases {
        let tokens = crate::lexer::tokenize(src).unwrap();
        crate::parser::Parser::parse(tokens)
            .unwrap_or_else(|e| panic!("failed to parse '{src}': {e:?}"));
    }
}

// ── Comprehensive pointer e2e tests ───────────────────────────

#[test]
fn test_ptr_func_param_e2e() {
    // Full e2e: pass &x to a function that writes through the pointer
    let src = "
        void set(int *p, int v) { *p = v; }
        int main() {
            int x = 0;
            set(&x, 42);
            return x;
        }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_ptr_comparison_two_vars() {
    // Two distinct stack variables should have different addresses
    let src = "
        int main() {
            int x = 1;
            int y = 2;
            int *p = &x;
            int *q = &y;
            return p != q;
        }";
    assert_eq!(compile_and_run(src), Some(1));
}

#[test]
fn test_ptr_swap_e2e() {
    // Full e2e swap via pointers
    let src = "
        void swap(int *a, int *b) {
            int t = *a;
            *a = *b;
            *b = t;
        }
        int main() {
            int x = 1;
            int y = 2;
            swap(&x, &y);
            return x * 10 + y;
        }";
    assert_eq!(compile_and_run(src), Some(21));
}

#[test]
fn test_ptr_multiple_params() {
    // Function taking 3 pointer params and writing through all
    let src = "
        void set3(int *a, int *b, int *c) {
            *a = 10;
            *b = 20;
            *c = 30;
        }
        int main() {
            int x = 0;
            int y = 0;
            int z = 0;
            set3(&x, &y, &z);
            return x + y + z;
        }";
    assert_eq!(compile_and_run(src), Some(60));
}

#[test]
fn test_ptr_in_loop() {
    // Write through a pointer in a loop
    let src = "
        int main() {
            int sum = 0;
            int *p = &sum;
            int i = 0;
            while (i < 5) {
                *p = *p + i;
                i = i + 1;
            }
            return sum;
        }";
    assert_eq!(compile_and_run(src), Some(10));
}

#[test]
fn test_ptr_nested_deref() {
    // Pointer to pointer: **pp
    let src = "
        int main() {
            int x = 99;
            int *p = &x;
            int **pp = &p;
            return **pp;
        }";
    assert_eq!(compile_and_run(src), Some(99));
}

#[test]
fn test_ptr_char_deref() {
    // char pointer: address-of a char, dereference, verify 1-byte semantics
    let src = "
        int main() {
            char c = 65;
            char *p = &c;
            return *p;
        }";
    assert_eq!(compile_and_run(src), Some(65));
}

#[test]
fn test_ptr_long_deref() {
    // long pointer: address-of a long, dereference
    let src = "
        int main() {
            long x = 77;
            long *p = &x;
            return (int)*p;
        }";
    assert_eq!(compile_and_run(src), Some(77));
}

#[test]
fn test_ptr_mixed_types_func() {
    // Function taking both int* and char*
    let src = "
        void fill(int *ip, char *cp) {
            *ip = 50;
            *cp = 5;
        }
        int main() {
            int x = 0;
            char c = 0;
            fill(&x, &c);
            return x + c;
        }";
    assert_eq!(compile_and_run(src), Some(55));
}

#[test]
fn test_ptr_index_write() {
    // Write through index syntax: p[0] = 77
    let src = "
        int main() {
            int x = 0;
            int *p = &x;
            p[0] = 77;
            return x;
        }";
    assert_eq!(compile_and_run(src), Some(77));
}

#[test]
fn test_ptr_deref_assign_expr() {
    // *p = *p + 10 pattern
    let src = "
        int main() {
            int x = 5;
            int *p = &x;
            *p = *p + 10;
            return x;
        }";
    assert_eq!(compile_and_run(src), Some(15));
}

#[test]
fn test_ptr_cast_char_int_roundtrip() {
    // Cast between char* and int*: write as int, read back
    let src = "
        int main() {
            int x = 42;
            char *cp = (char *)&x;
            int *ip = (int *)cp;
            return *ip;
        }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_ptr_addr_of_literal_error() {
    // Address-of a non-lvalue (literal) should be an error
    let result = compile_source("int main() { int *p = &42; return 0; }");
    assert!(result.is_err());
}

// ── Extern declarations and string literals ──────────────────────────

#[test]
fn test_extern_abs() {
    let src = "extern int abs(int x); int main() { return abs(-42) - 42; }";
    assert_eq!(compile_and_run(src), Some(0));
}

#[test]
fn test_extern_exit() {
    let src = "extern void exit(int code); int main() { exit(7); return 0; }";
    assert_eq!(compile_and_run(src), Some(7));
}

#[test]
fn test_extern_puts() {
    // Verify extern puts with string literal argument compiles and links.
    // We use exit() to avoid register clobber issues with return values.
    let src = r#"
        extern int puts(char *s);
        extern void exit(int code);
        int main() {
            puts("hi");
            exit(0);
            return 1;
        }"#;
    assert_eq!(compile_and_run(src), Some(0));
}

#[test]
fn test_string_lit_deref() {
    let src = r#"int main() { char *s = "AB"; return *s; }"#;
    assert_eq!(compile_and_run(src), Some(65));
}

#[test]
fn test_string_lit_index() {
    let src = r#"int main() { char *s = "ABC"; return s[2]; }"#;
    assert_eq!(compile_and_run(src), Some(67));
}

#[test]
fn test_string_lit_escape() {
    // Verify escape sequences work: \n becomes 0x0A
    let src = r#"int main() { char *s = "a\n"; return s[1]; }"#;
    assert_eq!(compile_and_run(src), Some(10)); // 0x0A = 10
}

#[test]
fn test_extern_malloc_free() {
    // Verify malloc + free extern calls. We avoid holding values across
    // call boundaries by reading the result right before returning.
    let src = r#"
        extern void *malloc(long size);
        extern void free(void *ptr);
        int main() {
            int *p = (int *)malloc(8);
            *p = 42;
            int v = *p - 42;
            free((void *)p);
            return 0;
        }"#;
    // If malloc/free resolve and don't crash, the test passes.
    assert_eq!(compile_and_run(src), Some(0));
}

#[test]
fn test_extern_arity_error() {
    let src = "extern int abs(int x); int main() { return abs(1, 2); }";
    let result = compile_source(src);
    assert!(result.is_err());
}

#[test]
fn test_string_empty() {
    let src = r#"int main() { char *s = ""; return *s; }"#;
    assert_eq!(compile_and_run(src), Some(0));
}

#[test]
fn test_extern_multiple_decls() {
    let src = r#"
        extern int abs(int x);
        extern void exit(int code);
        int main() {
            if (abs(-5) == 5) {
                exit(0);
            }
            return 1;
        }"#;
    assert_eq!(compile_and_run(src), Some(0));
}

// ── Regression tests for string literal codegen fixes ───────────────

#[test]
fn test_string_lit_high_bytes() {
    // Regression: packed I32/I16 stores used signed from_le_bytes which
    // sign-extended bytes with the high bit set (>= 0x80).
    // Uses a stack-allocated char array since string literals are now in .rodata.
    let src = r#"
        int main() {
            char s[4];
            s[0] = (char)200;
            return (int)(unsigned char)s[0] - 200 + 42;
        }"#;
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_string_lit_many_stores() {
    // Regression: many stores in one block exhausted registers when all
    // effectful operand VRegs were kept alive until end of block.
    // Deadline-based liveness fixes this by letting VRegs die at their
    // barrier position.
    // Uses a stack-allocated char array since string literals are now in .rodata.
    let src = r#"
        int main() {
            char s[4];
            s[0] = (char)65;
            s[1] = (char)66;
            int a = (int)(unsigned char)s[0];
            int b = (int)(unsigned char)s[1];
            return a + b - (65 + 66) + 42;
        }"#;
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_string_lit_long_packed() {
    // Regression: slot size not rounded to multiple of 8 could overflow.
    // 10 chars + null = 11 bytes exercises I64 + I16 + I8 tail stores.
    let src = r#"
        int main() {
            char *s = "ABCDEFGHIJ";
            return s[0] + s[9] - (65 + 74) + 42;
        }"#;
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_string_lit_exact_8() {
    // 7 chars + null = 8 bytes: one exact I64 store, no tail.
    let src = r#"
        int main() {
            char *s = "1234567";
            return s[6] - 48 - 7 + 42;
        }"#;
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_high_register_pressure() {
    // Regression: 3 pointer writes + 3 reads in one block previously exhausted
    // registers. Deadline-based liveness + frame layout fix resolved this.
    // Uses a stack-allocated char array since string literals are now in .rodata.
    let src = r#"
        int main() {
            char s[8];
            s[0] = (char)200;
            s[1] = (char)128;
            s[2] = (char)255;
            int sum = (int)(unsigned char)s[0]
                    + (int)(unsigned char)s[1]
                    + (int)(unsigned char)s[2];
            return sum - (200 + 128 + 255) + 42;
        }"#;
    assert_eq!(compile_and_run(src), Some(42));
}

// ── LoadResult / CallResult barrier-group regression tests ───────────────────
//
// These tests exercise the two bugs that were fixed in assign_barrier_groups:
//
//   Bug 1: LoadResult/CallResult VRegs got wrong barrier groups (group 0 or
//     the consuming barrier's group). Fix: anchor them at barrier_k + 1.
//
//   Bug 2: Within a barrier group, LoadResult/CallResult VRegs could appear
//     AFTER pure ops, causing regalloc to think their register was free.
//     Fix: sort barrier results to front of their group.

// Triple swap through pointers — stresses multiple simultaneous LoadResults.
//
// Three loads and three stores in one function body create three generations
// of LoadResults that must be assigned to distinct groups and appear before
// their consuming pure ops in the schedule.
#[test]
fn test_triple_swap_via_pointers() {
    let src = r#"
        int triple_sum(int *a, int *b, int *c) {
            int va = *a;
            int vb = *b;
            int vc = *c;
            *a = vb;
            *b = vc;
            *c = va;
            return *a + *b + *c;
        }
        int main() {
            int x = 1;
            int y = 2;
            int z = 3;
            int s = triple_sum(&x, &y, &z);
            return s - 6;
        }"#;
    // loads 1,2,3 then stores 2,3,1; reloads are 2+3+1=6; result - 6 = 0
    assert_eq!(compile_and_run(src), Some(0));
}

// Load-then-compute — load a value and use it alongside another load result.
//
// Stresses LoadResult + pure op same-group ordering (Bug 2): both the
// load result and an Iconst live in the same barrier group, and the load
// result must appear first so regalloc sees it alive.
#[test]
fn test_load_then_compute_with_second_load() {
    let src = r#"
        int main() {
            int a = 10;
            int b = 20;
            int *pa = &a;
            int *pb = &b;
            int x = *pa + 5;
            int y = *pb * 2;
            return x + y - 55;
        }"#;
    // x = 10 + 5 = 15, y = 20 * 2 = 40, sum = 55, 55 - 55 = 0
    assert_eq!(compile_and_run(src), Some(0));
}

// Call result used in expression — tests CallResult barrier-group assignment.
//
// Before the fix, CallResult could get group 0 (no operands path) or be
// moved to the consuming barrier's group by vreg_to_arg. The result is used
// in an arithmetic expression alongside another value.
#[test]
fn test_call_result_in_expression() {
    let src = r#"
        int double_it(int x) { return x + x; }
        int main() {
            int a = 7;
            int b = 3;
            int r = double_it(a) + b;
            return r - 17;
        }"#;
    // double_it(7) = 14, 14 + 3 = 17, 17 - 17 = 0
    assert_eq!(compile_and_run(src), Some(0));
}

// Many loads in one expression — reads from 4 pointers and combines results.
//
// Maximum pressure on LoadResult group ordering: four LoadResults must each
// get distinct correct groups and appear before pure ops that use them.
// Before the fix, even two wrong groups could corrupt register allocation.
#[test]
fn test_four_loads_in_expression() {
    let src = r#"
        int sum_four(int *a, int *b, int *c, int *d) {
            return *a + *b + *c + *d;
        }
        int main() {
            int w = 1;
            int x = 2;
            int y = 3;
            int z = 4;
            return sum_four(&w, &x, &y, &z) - 10;
        }"#;
    // 1+2+3+4 = 10, 10 - 10 = 0
    assert_eq!(compile_and_run(src), Some(0));
}

// Load result mixed with call — stresses both LoadResult and CallResult groups.
//
// A load happens before a call, and the loaded value must survive across the
// call (caller-saved register clobber). The call result is then combined with
// the loaded value. Both barrier-group bugs could manifest here.
#[test]
fn test_load_value_across_call() {
    let src = r#"
        int increment(int x) { return x + 1; }
        int main() {
            int val = 41;
            int *p = &val;
            int loaded = *p;
            int r = increment(loaded);
            return r;
        }"#;
    // loaded = 41, increment(41) = 42
    assert_eq!(compile_and_run(src), Some(42));
}

// ── Struct support tests ──────────────────────────────────────────────

#[test]
fn test_struct_field_access() {
    let src = "
        struct Point {
            int x;
            int y;
        };
        int main() {
            struct Point p;
            p.x = 10;
            p.y = 20;
            return p.x + p.y;
        }";
    assert_eq!(compile_and_run(src), Some(30));
}

#[test]
fn test_struct_pointer_arrow() {
    let src = "
        struct Point {
            int x;
            int y;
        };
        void set_x(struct Point *p, int v) {
            p->x = v;
        }
        int main() {
            struct Point p;
            p.x = 0;
            p.y = 0;
            set_x(&p, 42);
            return p.x;
        }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_struct_copy() {
    let src = "
        struct Pair {
            int x;
            int y;
        };
        int main() {
            struct Pair a;
            a.x = 1;
            a.y = 2;
            struct Pair b;
            b = a;
            return b.x + b.y;
        }";
    assert_eq!(compile_and_run(src), Some(3));
}

#[test]
fn test_struct_sizeof() {
    // int (4 bytes) + padding (4 bytes) + long (8 bytes) = 16
    let src = "
        struct Mixed {
            int i;
            long l;
        };
        int main() {
            return (int)sizeof(struct Mixed);
        }";
    assert_eq!(compile_and_run(src), Some(16));
}

#[test]
fn test_struct_nested() {
    let src = "
        struct Inner {
            int v;
        };
        struct Outer {
            struct Inner i;
            int w;
        };
        int main() {
            struct Outer o;
            o.i.v = 7;
            o.w = 3;
            return o.i.v + o.w;
        }";
    assert_eq!(compile_and_run(src), Some(10));
}

#[test]
fn test_struct_by_value_param() {
    let src = "
        struct Pair {
            int x;
            int y;
        };
        int sum(struct Pair p) {
            return p.x + p.y;
        }
        int main() {
            struct Pair p;
            p.x = 20;
            p.y = 22;
            return sum(p);
        }";
    assert_eq!(compile_and_run(src), Some(42));
}

#[test]
fn test_struct_recursive_error() {
    let src = "
        struct Bad {
            struct Bad inner;
        };
        int main() { return 0; }";
    let result = compile_source(src);
    assert!(result.is_err());
}

#[test]
fn test_struct_undefined_error() {
    let src = "
        int main() {
            struct Nonexistent p;
            return 0;
        }";
    let result = compile_source(src);
    assert!(result.is_err());
}

#[test]
fn test_bit_field_misuse_is_refused() {
    for (members, body) in [
        ("int a : 33;", "return 0;"),
        ("int a : 0;", "return 0;"),
        ("int a : -1;", "return 0;"),
        ("float a : 3;", "return 0;"),
        ("int *a : 3;", "return 0;"),
        ("int : 3;", "return 0;"),
        ("int a : 3;", "struct s x; int *p = &x.a; return *p;"),
        ("int a : 3;", "struct s x; return (int)sizeof(x.a);"),
    ] {
        let source = format!("struct s {{ {members} }}; int main() {{ {body} }}");
        assert!(compile_source(&source).is_err(), "{members} {body}");
    }
}

#[test]
fn test_variadic_misuse_is_refused() {
    let list = "__builtin_va_list list;";
    let start = "__builtin_va_start(list, n);";
    for source in [
        format!("int f(int n) {{ {list} {start} return n; }}"),
        "int f(int n, ...) { int list; __builtin_va_start(list, n); return n; }".to_string(),
        format!("int f(int n, ...) {{ {list} {start} return __builtin_va_arg(list, char); }}"),
        format!("int f(int n, ...) {{ {list} {start} return __builtin_va_arg(list, float); }}"),
        "__attribute__((ms_abi)) int f(int n, ...) { return n; }".to_string(),
    ] {
        assert!(compile_source(&source).is_err(), "{source}");
    }
}

#[test]
fn test_musttail_that_cannot_jump_is_refused() {
    let tail = "__attribute__((musttail)) return";
    let seven = "int a, int b, int c, int d, int e, int f, int g";
    for source in [
        // Another type, a callee with `...`, more stack than was passed, and no call at all.
        format!("long g(int n); int f(int n) {{ {tail} g(n); }}"),
        format!("int g(int n, ...); int f(int n) {{ {tail} g(n); }}"),
        format!("int g({seven}); int f(int n) {{ {tail} g(n, 1, 2, 3, 4, 5, 6); }}"),
        format!("int f(int n) {{ {tail} n + 1; }}"),
        format!("int f(int n) {{ {tail} __builtin_popcount(n); }}"),
        format!("__attribute__((ms_abi)) int g(int n); int f(int n) {{ {tail} g(n); }}"),
    ] {
        assert!(compile_source(&source).is_err(), "{source}");
    }
    let fits = format!("int h({seven}); int f({seven}) {{ {tail} h(g, f, e, d, c, b, a); }}");
    compile_source(&fits).expect("compiles");
}

/// Without SSE registers there is nothing in them to save.
#[test]
fn test_variadic_function_without_sse() {
    let source = "
        int f(int n, ...) {
            __builtin_va_list list;
            __builtin_va_start(list, n);
            return __builtin_va_arg(list, int);
        }";
    let opts = CompileOptions {
        sse: false,
        ..CompileOptions::o1()
    };
    compile_source_with_opts(source, &opts).expect("compiles");
}

#[test]
fn test_misplaced_local_declarations_are_refused() {
    for body in [
        "extern int x = 3; return x;",
        "int x = 1; { extern int x; return x; }",
        "static int f(int); return f(1);",
        "int f(int n) { return n; } return f(1);",
    ] {
        let source = format!("int main() {{ {body} }}");
        assert!(compile_source(&source).is_err(), "{body}");
    }
}

#[test]
fn test_struct_of_another_type_is_refused() {
    let types = "struct a { int x; }; struct b { int x; };";
    for body in [
        "int f(struct a s) { return s.x; } int main() { struct b t; t.x = 1; return f(t); }",
        "struct a f(struct b t) { return t; } int main() { return 0; }",
        "int f(struct a s) { return s.x; } int main() { return f(1); }",
        "int main() { struct a s; struct b t; s.x = t.x = 1; return (s.x ? s : t).x; }",
        "struct c f(void); int main() { f(); return 0; }",
    ] {
        let source = format!("{types} {body}");
        assert!(compile_source(&source).is_err(), "{body}");
    }
}

/// A definition with no caller in its own translation unit must survive
/// separate compilation: the caller may be in another object.
#[test]
fn test_uncalled_definition_survives_separate_compilation() {
    let src = "
        int helper(int x) { return x * 3; }
        int main() { return 0; }";

    let mut opts = blitzgen::compile::CompileOptions::o1();
    assert!(!opts.whole_program);
    let obj = compile_to_object_with_opts(src, &opts).expect("compile failed");
    let names: Vec<&str> = obj.functions.iter().map(|f| f.name.as_str()).collect();
    assert!(names.contains(&"helper"), "got {names:?}");
    assert!(names.contains(&"main"), "got {names:?}");

    opts.whole_program = true;
    let obj = compile_to_object_with_opts(src, &opts).expect("compile failed");
    let names: Vec<&str> = obj.functions.iter().map(|f| f.name.as_str()).collect();
    assert!(!names.contains(&"helper"), "got {names:?}");
    assert!(names.contains(&"main"), "got {names:?}");
}

/// Every loop header is either on a 16-byte boundary or more than `MAX_SKIP`
/// bytes from the next one.
///
/// That is the alignment policy stated as a property of the emitted code, so it
/// holds whatever the code generator does next. It fails if the pass is not
/// wired up, and it fails if the offset it pads against leaves out the prologue
/// -- which is encoded separately from the instruction stream and is part of
/// every absolute offset.
///
/// **The variants are what make it a check.** A single program proves nothing:
/// its loops may sit 9 to 15 bytes from a boundary, which the policy declines to
/// pad, and the assertion then holds with the pass switched off. Each variant
/// puts a different number of instructions in front of the loop and so moves it
/// to a different offset modulo 16; the test requires that some variant was
/// paddable before it trusts its own verdict.
#[test]
fn loop_headers_are_aligned_or_too_far_to_be_worth_it() {
    use blitzgen::emit::align::MAX_SKIP;

    let mut aligned_off = CompileOptions::o1();
    aligned_off.enable_nop_alignment = false;
    let aligned_on = CompileOptions::o1();

    let mut paddable_without_the_pass = 0;
    let mut checked = 0;

    for shift in 0..8 {
        let filler = "total = total + 3;\n".repeat(shift);
        let src = format!(
            "extern int printf(char* fmt, int a);
             int main() {{
                 int total = 0;
                 int i = 0;
                 {filler}
                 while (i < 100) {{
                     int j = 0;
                     while (j < i) {{ total = total + i * j; j = j + 1; }}
                     i = i + 1;
                 }}
                 printf(\"%d\\n\", total);
                 return 0;
             }}"
        );

        for target in loop_headers(&src, &aligned_off) {
            let misalign = target % 16;
            if misalign != 0 && 16 - misalign <= MAX_SKIP {
                paddable_without_the_pass += 1;
            }
        }

        for target in loop_headers(&src, &aligned_on) {
            let misalign = target % 16;
            assert!(
                misalign == 0 || 16 - misalign > MAX_SKIP,
                "loop header at {target:#x} (shift {shift}) is {} bytes from the \
                 next boundary, within MAX_SKIP, and should have been padded",
                16 - misalign,
            );
            checked += 1;
        }
    }

    assert!(checked > 0, "no loop found to check");
    assert!(
        paddable_without_the_pass > 0,
        "no variant put a loop header within MAX_SKIP of a boundary, so this \
         assertion would hold with the pass switched off"
    );
}

/// Every loop header in the compiled program: an address that a jump later in
/// the listing targets. Empty if objdump is unavailable.
fn loop_headers(src: &str, opts: &CompileOptions) -> Vec<usize> {
    let obj = compile_to_object_with_opts(src, opts).expect("compile failed");
    let mut out = Vec::new();
    for fi in &obj.functions {
        let code = &obj.code[fi.offset..fi.offset + fi.size];
        let Some(disasm) = blitzgen::disasm::objdump_disasm(code) else {
            return Vec::new();
        };
        out.extend(backward_jump_targets(&disasm));
    }
    out
}

/// Addresses that a jump earlier in the listing targets: a loop header, as the
/// emitted stream sees it.
fn backward_jump_targets(disasm: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for line in disasm.lines() {
        let Some((addr, rest)) = line.split_once(':') else {
            continue;
        };
        let Ok(addr) = usize::from_str_radix(addr.trim(), 16) else {
            continue;
        };
        // `\t<encoded bytes>\t<mnemonic>    <operands>`
        let Some((_, text)) = rest.rsplit_once('\t') else {
            continue;
        };
        let mut words = text.split_whitespace();
        let (Some(mnemonic), Some(operand)) = (words.next(), words.next()) else {
            continue;
        };
        // Conditional jumps only. A rotated loop closes on its test, so a
        // backward `jmp` is the branch *out* of one, to an exit the trace laid
        // before the body -- and padding an exit is padding code no iteration
        // runs. Which is the same reason `emit::loop_header_labels` is gone:
        // the emitted stream cannot tell a loop from a join, and only the CFG
        // can.
        if !mnemonic.starts_with('j') || mnemonic == "jmp" {
            continue;
        }
        let Some(hex) = operand.strip_prefix("0x") else {
            continue;
        };
        if let Ok(target) = usize::from_str_radix(hex, 16)
            && target <= addr
            && !out.contains(&target)
        {
            out.push(target);
        }
    }
    out
}

/// `(void)` is an empty parameter list, in a definition, a forward declaration
/// and an extern declaration alike (C17 6.7.6.3p10).
#[test]
fn test_void_parameter_list() {
    let src = "
        extern int getpid(void);
        int five(void);
        int five(void) { return 5; }
        int main(void) { return five() + (getpid() > 0); }";
    assert_eq!(compile_and_run(src), Some(6));
}

#[test]
fn test_parameter_list_errors() {
    let void_param = compile_source("int f(void x) { return 0; } int main() { return 0; }");
    assert!(void_param.unwrap_err().msg.contains("type void"));
    let unnamed = compile_source("int f(int) { return 0; } int main() { return 0; }");
    assert!(unnamed.unwrap_err().msg.contains("needs a name"));
    let declared = compile_source("int f(int, long); int main() { return 0; }");
    assert!(declared.is_ok());
}

/// Specifier combinations C17 6.7.2p2 has no type for are diagnosed, as is a
/// `void` variable.
#[test]
fn test_invalid_type_specifiers() {
    for ty in [
        "unsigned float",
        "long char",
        "short long",
        "signed unsigned",
        "long double",
        "int int",
        "long long long",
    ] {
        let src = format!("int main() {{ {ty} x; return 0; }}");
        let e = compile_source(&src).expect_err(ty);
        assert!(e.msg.contains("type specifiers"), "{ty}: {}", e.msg);
    }
    let void_var = compile_source("int main() { void x; return 0; }");
    assert!(void_var.unwrap_err().msg.contains("type void"));
}
