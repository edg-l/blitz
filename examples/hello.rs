//! A whole program with no C in it: `main` calls libc's `puts` on a string constant.
//!
//! cargo run --example hello

use blitzgen::compile::{CompileOptions, compile_module_with_globals};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::types::Type;

mod support;

pub(crate) fn main() {
    let mut b = FunctionBuilder::new("main", &[], &[Type::I32]);
    let text = b.global_addr("greeting");
    b.call("puts", &[text], &[Type::I32]);
    let ok = b.iconst(0, Type::I32);
    b.ret(Some(ok));

    let rodata = vec![support::c_string("greeting", "Hello from blitz!")];
    let main = b.finalize().expect("valid IR");
    let obj = compile_module_with_globals(
        vec![main],
        &CompileOptions::default(),
        vec![],
        rodata,
        vec![],
    )
    .expect("compiles");

    assert_eq!(support::run("hello", &obj, None), "Hello from blitz!\n");
}
