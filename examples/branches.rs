//! A loop with an `if` / `else if` inside that comes out four elements at a time.
//!
//! cargo run --example branches -- --asm
//!
//! ```c
//! for (long i = 0; i < 4096; i++) {
//!     if (v[i] > 1000) total += 1000;
//!     else if (v[i] > 0) total += v[i];
//! }
//! ```
//!
//! The arms only choose what to add. The vector loop has no branch for them: it compares
//! four elements at once and uses the results as masks. Look for `pcmpgtd` in the listing.

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
int clamped_total(const int *v);
int main(void) {
    static int v[4096];
    int expected = 0;
    for (int i = 0; i < 4096; i++) {
        v[i] = i * 7919 % 4001 - 2000;
        expected += v[i] > 1000 ? 1000 : v[i] > 0 ? v[i] : 0;
    }
    if (clamped_total(v) != expected) return 1;
    printf("clamped total: %d\n", expected);
}
"#;

pub(crate) fn main() {
    let mut b = FunctionBuilder::new("clamped_total", &[Type::I64], &[Type::I32]);
    let v = b.params()[0];
    let (header, state) = b.create_block_with_params(&[Type::I64, Type::I32]);
    let (i, total) = (state[0], state[1]);
    let body = b.create_block();
    let large = b.create_block();
    let not_large = b.create_block();
    let positive = b.create_block();
    let (next, new_total) = b.create_block_with_params(&[Type::I32]);
    let exit = b.create_block();
    let start = b.const_i64(0);
    let nothing = b.iconst(0, Type::I32);
    b.jump(header, &[start, nothing]);

    b.set_block(header);
    let len = b.const_i64(4096);
    let more = b.icmp(CondCode::Slt, i, len);
    b.branch(more, body, exit, &[], &[]);

    b.set_block(body);
    let addr = b.elem_addr(v, i, 4);
    let x = b.load(addr, Type::I32);
    let limit = b.iconst(1000, Type::I32);
    let is_large = b.icmp(CondCode::Sgt, x, limit);
    b.branch(is_large, large, not_large, &[], &[]);

    b.set_block(large);
    let sum = b.add(total, limit);
    b.jump(next, &[sum]);

    b.set_block(not_large);
    let zero = b.iconst(0, Type::I32);
    let is_positive = b.icmp(CondCode::Sgt, x, zero);
    b.branch(is_positive, positive, next, &[], &[total]);

    b.set_block(positive);
    let sum = b.add(total, x);
    b.jump(next, &[sum]);

    b.set_block(next);
    let one = b.const_i64(1);
    let after = b.add(i, one);
    b.jump(header, &[after, new_total[0]]);

    b.set_block(exit);
    b.ret(Some(total));

    let function = b.finalize().expect("valid IR");
    let obj = compile(function, &CompileOptions::default(), None).expect("compiles");
    // The C program exits with 1 if the total is wrong.
    support::run("branches", &obj, Some(C));
}
