//! A recursive sum that comes out with neither the recursion nor a loop.
//!
//! cargo run --example closed_form -- --asm
//!
//! ```c
//! uint64_t sum(uint64_t n, uint64_t acc) { return n == 0 ? acc : sum(n - 1, acc + n * 3); }
//! ```
//!
//! The call in tail position becomes a loop, and a loop that only counts and sums becomes
//! its formula. The listing has no jump backwards, so a billion steps cost what one does.

use blitzgen::compile::{CompileOptions, compile_module};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
unsigned long sum(unsigned long n, unsigned long acc);
int main(void) {
    printf("sum(10) = %lu\n", sum(10, 0));
    printf("sum(1000000000) = %lu\n", sum(1000000000, 0));
}
"#;

pub(crate) fn main() {
    let mut b = FunctionBuilder::new("sum", &[Type::I64, Type::I64], &[Type::I64]);
    let (n, acc) = (b.params()[0], b.params()[1]);
    let done = b.create_block();
    let recurse = b.create_block();
    let zero = b.const_i64(0);
    let at_end = b.icmp(CondCode::Eq, n, zero);
    b.branch(at_end, done, recurse, &[], &[]);

    b.set_block(done);
    b.ret(Some(acc));

    b.set_block(recurse);
    let three = b.const_i64(3);
    let term = b.mul(n, three);
    let total = b.add(acc, term);
    let one = b.const_i64(1);
    let rest = b.sub(n, one);
    let answer = b.call("sum", &[rest, total], &[Type::I64])[0];
    b.ret(Some(answer));

    let functions = vec![b.finalize().expect("valid IR")];
    let obj = compile_module(functions, &CompileOptions::default()).expect("compiles");
    assert_eq!(
        support::run("closed_form", &obj, Some(C)),
        "sum(10) = 165\nsum(1000000000) = 1500000001500000000\n"
    );
}
