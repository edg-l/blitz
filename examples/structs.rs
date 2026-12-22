//! An array of C structs, updated in place.
//!
//! cargo run --example structs
//!
//! `Layout::c` applies C's padding rules. The C side can declare the struct as usual.

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::layout::Layout;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
struct particle { int id; double x, v; };
void step(struct particle *p, long n, double dt);
int main(void) {
    struct particle p[] = {{1, 0.0, 2.0}, {2, 10.0, -4.0}, {3, 5.0, 0.5}};
    for (int i = 0; i < 4; i++) step(p, 3, 0.25);
    for (int i = 0; i < 3; i++) printf("particle %d: x = %.2f\n", p[i].id, p[i].x);
}
"#;

pub(crate) fn main() {
    let particle = Layout::c(&[Type::I32, Type::F64, Type::F64]);
    const X: usize = 1;
    const V: usize = 2;
    assert_eq!(particle.offsets(), [0, 8, 16]);

    let mut b = FunctionBuilder::new("step", &[Type::I64, Type::I64, Type::F64], &[]);
    let (particles, len, dt) = (b.params()[0], b.params()[1], b.params()[2]);
    let (header, i) = b.create_block_with_params(&[Type::I64]);
    let i = i[0];
    let body = b.create_block();
    let exit = b.create_block();
    let zero = b.const_i64(0);
    b.jump(header, &[zero]);

    b.set_block(header);
    let more = b.icmp(CondCode::Slt, i, len);
    b.branch(more, body, exit, &[], &[]);

    b.set_block(body);
    let p = b.elem_addr(particles, i, i64::from(particle.stride()));
    let x = b.load_field(p, &particle, X);
    let v = b.load_field(p, &particle, V);
    let moved = b.fmul(v, dt);
    let x = b.fadd(x, moved);
    b.store_field(p, &particle, X, x);
    let one = b.const_i64(1);
    let next = b.add(i, one);
    b.jump(header, &[next]);

    b.set_block(exit);
    b.ret(None);

    let step = b.finalize().expect("valid IR");
    let obj = compile(step, &CompileOptions::default(), None).expect("compiles");
    assert_eq!(
        support::run("structs", &obj, Some(C)),
        "particle 1: x = 2.00\nparticle 2: x = 6.00\nparticle 3: x = 5.50\n"
    );
}
