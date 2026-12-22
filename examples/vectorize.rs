//! A plain byte loop that comes out sixteen bytes at a time.
//!
//! cargo run --example vectorize -- --asm
//!
//! The IR darkens one row of 1024 pixels byte by byte. The vectorizer rewrites it with SSE2:
//! look for `paddb` in the listing. It needs loop bounds that are constants, like the 1024
//! here.

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
void darken(unsigned char *row);
int main(void) {
    static unsigned char row[1024];
    for (int i = 0; i < 1024; i++) row[i] = 40 + i % 200;
    darken(row);
    for (int i = 0; i < 1024; i++) if (row[i] != i % 200) return 1;
    puts("1024 pixels darkened");
}
"#;

pub fn main() {
    let mut b = FunctionBuilder::new("darken", &[Type::I64], &[]);
    let row = b.params()[0];
    let (header, i) = b.create_block_with_params(&[Type::I64]);
    let i = i[0];
    let body = b.create_block();
    let exit = b.create_block();
    let zero = b.const_i64(0);
    b.jump(header, &[zero]);

    b.set_block(header);
    let width = b.const_i64(1024);
    let more = b.icmp(CondCode::Slt, i, width);
    b.branch(more, body, exit, &[], &[]);

    b.set_block(body);
    let pixel = b.elem_addr(row, i, 1);
    let old = b.load(pixel, Type::I8);
    let by = b.iconst(40, Type::I8);
    let new = b.sub(old, by);
    b.store(pixel, new);
    let one = b.const_i64(1);
    let next = b.add(i, one);
    b.jump(header, &[next]);

    b.set_block(exit);
    b.ret(None);

    let darken = b.finalize().expect("valid IR");
    let obj = compile(darken, &CompileOptions::default(), None).expect("compiles");
    support::run("vectorize", &obj, Some(C));
}
