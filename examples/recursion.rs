//! Functions that call themselves and each other.
//!
//! cargo run --example recursion
//!
//! `is_even` and `is_odd` call each other a hundred million times. At `-O1` a call in tail
//! position becomes a jump. The stack does not grow.

use blitzgen::compile::{CompileOptions, compile_module};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
long fib(long), is_even(long);
int main(void) {
    printf("fib(30) = %ld\n", fib(30));
    printf("is_even(100000001) = %ld\n", is_even(100000001));
}
"#;

/// `fn fib(n) { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }`
fn fib() -> Function {
    let mut b = FunctionBuilder::new("fib", &[Type::I64], &[Type::I64]);
    let n = b.params()[0];
    let small = b.create_block();
    let recurse = b.create_block();
    let two = b.const_i64(2);
    let is_small = b.icmp(CondCode::Slt, n, two);
    b.branch(is_small, small, recurse, &[], &[]);

    b.set_block(small);
    b.ret(Some(n));

    b.set_block(recurse);
    let one = b.const_i64(1);
    let n1 = b.sub(n, one);
    let n2 = b.sub(n, two);
    let f1 = b.call("fib", &[n1], &[Type::I64])[0];
    let f2 = b.call("fib", &[n2], &[Type::I64])[0];
    let sum = b.add(f1, f2);
    b.ret(Some(sum));
    b.finalize().expect("valid IR")
}

/// `fn name(n) { if n == 0 { at_zero } else { other(n - 1) } }`
fn parity(name: &str, other: &str, at_zero: i64) -> Function {
    let mut b = FunctionBuilder::new(name, &[Type::I64], &[Type::I64]);
    let n = b.params()[0];
    let stop = b.create_block();
    let recurse = b.create_block();
    let zero = b.const_i64(0);
    let at_end = b.icmp(CondCode::Eq, n, zero);
    b.branch(at_end, stop, recurse, &[], &[]);

    b.set_block(stop);
    let answer = b.const_i64(at_zero);
    b.ret(Some(answer));

    b.set_block(recurse);
    let one = b.const_i64(1);
    let rest = b.sub(n, one);
    let answer = b.call(other, &[rest], &[Type::I64])[0];
    b.ret(Some(answer));
    b.finalize().expect("valid IR")
}

pub(crate) fn main() {
    let functions = vec![
        fib(),
        parity("is_even", "is_odd", 1),
        parity("is_odd", "is_even", 0),
    ];
    let obj = compile_module(functions, &CompileOptions::default()).expect("compiles");
    assert_eq!(
        support::run("recursion", &obj, Some(C)),
        "fib(30) = 832040\nis_even(100000001) = 0\n"
    );
}
