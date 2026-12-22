//! A Rust-style enum and a `match` on it.
//!
//! cargo run --example tagged_enum
//!
//! ```text
//! enum Shape { Circle(f64), Rect(f64, f64), Empty }
//! match shape { Circle(r) => PI * r * r, Rect(w, h) => w * h, Empty => 0.0 }
//! ```
//!
//! An enum is a struct with the tag first. Each arm of the `match` is a block. All of
//! them jump to one block whose parameter is the value of the whole expression.

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::layout::Layout;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
struct shape { long tag; double a, b; };
double area(const struct shape *s);
int main(void) {
    struct shape circle = {0, 2.0}, rect = {1, 3.0, 4.5}, empty = {2};
    printf("circle %.3f, rect %.3f, empty %.3f\n", area(&circle), area(&rect), area(&empty));
}
"#;

pub(crate) fn main() {
    let shape = Layout::c(&[Type::I64, Type::F64, Type::F64]);
    const TAG: usize = 0;
    const A: usize = 1;
    const B: usize = 2;

    let mut b = FunctionBuilder::new("area", &[Type::I64], &[Type::F64]);
    let s = b.params()[0];
    let circle = b.create_block();
    let not_circle = b.create_block();
    let rect = b.create_block();
    let empty = b.create_block();
    let (done, result) = b.create_block_with_params(&[Type::F64]);

    let tag = b.load_field(s, &shape, TAG);
    let circle_tag = b.const_i64(0);
    let is_circle = b.icmp(CondCode::Eq, tag, circle_tag);
    b.branch(is_circle, circle, not_circle, &[], &[]);

    b.set_block(not_circle);
    let rect_tag = b.const_i64(1);
    let is_rect = b.icmp(CondCode::Eq, tag, rect_tag);
    b.branch(is_rect, rect, empty, &[], &[]);

    b.set_block(circle);
    let r = b.load_field(s, &shape, A);
    let rr = b.fmul(r, r);
    let pi = b.fconst(std::f64::consts::PI);
    let area = b.fmul(pi, rr);
    b.jump(done, &[area]);

    b.set_block(rect);
    let w = b.load_field(s, &shape, A);
    let h = b.load_field(s, &shape, B);
    let area = b.fmul(w, h);
    b.jump(done, &[area]);

    b.set_block(empty);
    let area = b.fconst(0.0);
    b.jump(done, &[area]);

    b.set_block(done);
    b.ret(Some(result[0]));

    let area = b.finalize().expect("valid IR");
    let obj = compile(area, &CompileOptions::default(), None).expect("compiles");
    assert_eq!(
        support::run("tagged_enum", &obj, Some(C)),
        "circle 12.566, rect 13.500, empty 0.000\n"
    );
}
