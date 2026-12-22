//! Insertion sort on a C array: nested loops, loads and stores.
//!
//! cargo run --example sort

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdio.h>
void sort(int *a, long n);
int main(void) {
    int a[] = {42, -7, 19, 0, 88, 3, -7, 56};
    sort(a, 8);
    for (int i = 0; i < 8; i++) printf("%d%c", a[i], i == 7 ? '\n' : ' ');
}
"#;

pub(crate) fn main() {
    // for i in 1..n {
    //     let value = a[i];
    //     let mut j = i;
    //     while j > 0 && a[j - 1] > value { a[j] = a[j - 1]; j -= 1; }
    //     a[j] = value;
    // }
    let mut b = FunctionBuilder::new("sort", &[Type::I64, Type::I64], &[]);
    let (a, n) = (b.params()[0], b.params()[1]);
    let (outer, i) = b.create_block_with_params(&[Type::I64]);
    let i = i[0];
    let pick = b.create_block();
    let (inner, j) = b.create_block_with_params(&[Type::I64]);
    let j = j[0];
    let compare = b.create_block();
    let shift = b.create_block();
    let place = b.create_block();
    let done = b.create_block();
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    b.jump(outer, &[one]);

    b.set_block(outer);
    let more = b.icmp(CondCode::Slt, i, n);
    b.branch(more, pick, done, &[], &[]);

    b.set_block(pick);
    let from = b.elem_addr(a, i, 4);
    let value = b.load(from, Type::I32);
    b.jump(inner, &[i]);

    b.set_block(inner);
    let not_first = b.icmp(CondCode::Sgt, j, zero);
    b.branch(not_first, compare, place, &[], &[]);

    b.set_block(compare);
    let slot = b.elem_addr(a, j, 4);
    let before = b.offset(slot, -4);
    let previous = b.load(before, Type::I32);
    let larger = b.icmp(CondCode::Sgt, previous, value);
    b.branch(larger, shift, place, &[], &[]);

    b.set_block(shift);
    b.store(slot, previous);
    let next = b.sub(j, one);
    b.jump(inner, &[next]);

    b.set_block(place);
    let to = b.elem_addr(a, j, 4);
    b.store(to, value);
    let next = b.add(i, one);
    b.jump(outer, &[next]);

    b.set_block(done);
    b.ret(None);

    let sort = b.finalize().expect("valid IR");
    let obj = compile(sort, &CompileOptions::default(), None).expect("compiles");
    assert_eq!(
        support::run("sort", &obj, Some(C)),
        "-7 -7 0 3 19 42 56 88\n"
    );
}
