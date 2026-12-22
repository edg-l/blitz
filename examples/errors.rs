//! What happens when the IR is wrong: `finalize` returns an error that names the block.
//!
//! cargo run --example errors

use blitzgen::ir::builder::{BuildError, FunctionBuilder};
use blitzgen::ir::types::Type;

pub(crate) fn main() {
    // A block that never ends.
    let b = FunctionBuilder::new("no_return", &[], &[]);
    let error = b.finalize().expect_err("the block has no terminator");
    println!("no_return: {error}");
    assert!(matches!(error, BuildError::NoTerminator { .. }));

    // A jump that passes one value to a block expecting two.
    let mut b = FunctionBuilder::new("bad_edge", &[Type::I64], &[Type::I64]);
    let x = b.params()[0];
    let (next, values) = b.create_block_with_params(&[Type::I64, Type::I64]);
    b.jump(next, &[x]);
    b.set_block(next);
    b.ret(Some(values[0]));
    let error = b.finalize().expect_err("the jump passes too few values");
    println!("bad_edge: {error}");
    assert!(matches!(error, BuildError::ArgCountMismatch { .. }));
}
