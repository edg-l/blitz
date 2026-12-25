//! Code compiled and called in the same process, with no linker and no file.
//!
//! cargo run --example jit
//!
//! The function calls back into this program, which the loader finds by the name it is
//! given.

use std::ffi::c_void;
use std::mem;

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::emit::jit::LoadedCode;
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;
use blitzgen::x86::features::CpuFeatures;

/// What the compiled code calls `weight`.
extern "C" fn weight(i: i64) -> i64 {
    i * i
}

/// `fn total(n) { let mut sum = 0; for i in 0..n { sum += weight(i); } sum }`
fn total() -> Function {
    let mut b = FunctionBuilder::new("total", &[Type::I64], &[Type::I64]);
    let n = b.params()[0];
    let (header, state) = b.create_block_with_params(&[Type::I64, Type::I64]);
    let (sum, i) = (state[0], state[1]);
    let body = b.create_block();
    let exit = b.create_block();
    let zero = b.const_i64(0);
    b.jump(header, &[zero, zero]);

    b.set_block(header);
    let more = b.icmp(CondCode::Slt, i, n);
    b.branch(more, body, exit, &[], &[]);

    b.set_block(body);
    let weighed = b.call("weight", &[i], &[Type::I64])[0];
    let sum_after = b.add(sum, weighed);
    let one = b.const_i64(1);
    let next = b.add(i, one);
    b.jump(header, &[sum_after, next]);

    b.set_block(exit);
    b.ret(Some(sum));
    b.finalize().expect("valid IR")
}

pub(crate) fn main() {
    // The code runs here and nowhere else, so it may use all this processor has.
    let opts = CompileOptions {
        cpu: CpuFeatures::native(),
        ..CompileOptions::o1()
    };
    let object = compile(total(), &opts, None).expect("compiles");
    let outside = |name: &str| (name == "weight").then_some(weight as *const c_void);
    let code = LoadedCode::load(&object, outside).expect("loads");
    let total = code.address("total").expect("it was just compiled");
    // SAFETY: `total` takes a 64-bit integer and returns one, and `code` outlives the calls.
    let total: extern "C" fn(i64) -> i64 = unsafe { mem::transmute(total) };
    println!("total(10) = {}", total(10));
    assert_eq!(total(10), 285);
    assert_eq!(total(0), 0);
}
