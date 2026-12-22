//! Three functions in one object file, called from C.
//!
//! cargo run --example basic

use blitzgen::compile::{CompileOptions, compile_module};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
long add(long, long), max(long, long), sum_to(long);
int main(void) {
    printf("add(3, 4) = %ld\n", add(3, 4));
    printf("max(-5, 3) = %ld\n", max(-5, 3));
    printf("sum_to(100) = %ld\n", sum_to(100));
}
"#;

/// `fn add(a, b) { a + b }`
fn add() -> Function {
    let mut b = FunctionBuilder::new("add", &[Type::I64, Type::I64], &[Type::I64]);
    let p = b.params().to_vec();
    let sum = b.add(p[0], p[1]);
    b.ret(Some(sum));
    b.finalize().expect("valid IR")
}

/// `fn max(a, b) { if a > b { a } else { b } }`, with a `select` instead of a branch.
fn max() -> Function {
    let mut b = FunctionBuilder::new("max", &[Type::I64, Type::I64], &[Type::I64]);
    let p = b.params().to_vec();
    let greater = b.icmp(CondCode::Sgt, p[0], p[1]);
    let larger = b.select(CondCode::Sgt, greater, p[0], p[1]);
    b.ret(Some(larger));
    b.finalize().expect("valid IR")
}

/// `fn sum_to(n) { let mut sum = 0; for i in 1..=n { sum += i; } sum }`
///
/// The loop's state, `sum` and `i`, is the parameter list of the block it jumps back to.
fn sum_to() -> Function {
    let mut b = FunctionBuilder::new("sum_to", &[Type::I64], &[Type::I64]);
    let n = b.params()[0];
    let (header, state) = b.create_block_with_params(&[Type::I64, Type::I64]);
    let (sum, i) = (state[0], state[1]);
    let body = b.create_block();
    let exit = b.create_block();
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    b.jump(header, &[zero, one]);

    b.set_block(header);
    let more = b.icmp(CondCode::Sle, i, n);
    b.branch(more, body, exit, &[], &[]);

    b.set_block(body);
    let sum_next = b.add(sum, i);
    let i_next = b.add(i, one);
    b.jump(header, &[sum_next, i_next]);

    b.set_block(exit);
    b.ret(Some(sum));
    b.finalize().expect("valid IR")
}

pub(crate) fn main() {
    let functions = vec![add(), max(), sum_to()];
    let obj = compile_module(functions, &CompileOptions::default()).expect("compiles");
    assert_eq!(
        support::run("basic", &obj, Some(C)),
        "add(3, 4) = 7\nmax(-5, 3) = 3\nsum_to(100) = 5050\n"
    );
}
