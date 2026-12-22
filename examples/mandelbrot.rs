//! The Mandelbrot set in ASCII: floating point and three nested loops.
//!
//! cargo run --example mandelbrot

use blitzgen::compile::{CompileOptions, compile_module};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;

mod support;

const WIDTH: i64 = 72;
const HEIGHT: i64 = 24;
const LIMIT: i64 = 200;

/// How many steps of `z = z*z + c` it takes `|z|` to pass 2, up to `LIMIT`.
fn escape_time() -> Function {
    let mut b = FunctionBuilder::new("escape_time", &[Type::F64, Type::F64], &[Type::I64]);
    let (cx, cy) = (b.params()[0], b.params()[1]);
    let (header, state) = b.create_block_with_params(&[Type::F64, Type::F64, Type::I64]);
    let (x, y, n) = (state[0], state[1], state[2]);
    let inside = b.create_block();
    let step = b.create_block();
    let exit = b.create_block();

    let origin = b.fconst(0.0);
    let start = b.const_i64(0);
    b.jump(header, &[origin, origin, start]);

    b.set_block(header);
    let limit = b.const_i64(LIMIT);
    let more = b.icmp(CondCode::Slt, n, limit);
    b.branch(more, inside, exit, &[], &[]);

    b.set_block(inside);
    let xx = b.fmul(x, x);
    let yy = b.fmul(y, y);
    let norm = b.fadd(xx, yy);
    let four = b.fconst(4.0);
    // Floating-point comparisons set the carry flag. They take the unsigned conditions.
    let bounded = b.fcmp(CondCode::Ule, norm, four);
    b.branch(bounded, step, exit, &[], &[]);

    b.set_block(step);
    let re = b.fsub(xx, yy);
    let x_next = b.fadd(re, cx);
    let xy = b.fmul(x, y);
    let im = b.fadd(xy, xy);
    let y_next = b.fadd(im, cy);
    let one = b.const_i64(1);
    let n_next = b.add(n, one);
    b.jump(header, &[x_next, y_next, n_next]);

    b.set_block(exit);
    b.ret(Some(n));
    b.finalize().expect("valid IR")
}

/// `main`: one `escape_time` and one `putchar` per character cell.
fn render() -> Function {
    let mut b = FunctionBuilder::new("main", &[], &[Type::I32]);
    let (rows, row) = b.create_block_with_params(&[Type::I64]);
    let row = row[0];
    let (columns, column) = b.create_block_with_params(&[Type::I64]);
    let column = column[0];
    let cell = b.create_block();
    let end_of_row = b.create_block();
    let done = b.create_block();
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    b.jump(rows, &[zero]);

    b.set_block(rows);
    let height = b.const_i64(HEIGHT);
    let more = b.icmp(CondCode::Slt, row, height);
    b.branch(more, columns, done, &[zero], &[]);

    b.set_block(columns);
    let width = b.const_i64(WIDTH);
    let more = b.icmp(CondCode::Slt, column, width);
    b.branch(more, cell, end_of_row, &[], &[]);

    b.set_block(cell);
    let mut coordinate = |index, scale: f64, origin: f64| {
        let index = b.int_to_float(index, Type::F64);
        let scale = b.fconst(scale);
        let scaled = b.fmul(index, scale);
        let origin = b.fconst(origin);
        b.fadd(scaled, origin)
    };
    let cx = coordinate(column, 3.0 / WIDTH as f64, -2.2);
    let cy = coordinate(row, 2.4 / (HEIGHT - 1) as f64, -1.2);
    let n = b.call("escape_time", &[cx, cy], &[Type::I64])[0];
    let shade = |b: &mut FunctionBuilder, c: char| b.iconst(i64::from(c as u32), Type::I32);
    let (hash, dot, space) = (shade(&mut b, '#'), shade(&mut b, '.'), shade(&mut b, ' '));
    let limit = b.const_i64(LIMIT);
    let never_left = b.icmp(CondCode::Eq, n, limit);
    let eight = b.const_i64(8);
    let slow = b.icmp(CondCode::Sgt, n, eight);
    let outside = b.select(CondCode::Sgt, slow, dot, space);
    let character = b.select(CondCode::Eq, never_left, hash, outside);
    b.call("putchar", &[character], &[Type::I32]);
    let next = b.add(column, one);
    b.jump(columns, &[next]);

    b.set_block(end_of_row);
    let newline = shade(&mut b, '\n');
    b.call("putchar", &[newline], &[Type::I32]);
    let next = b.add(row, one);
    b.jump(rows, &[next]);

    b.set_block(done);
    let ok = b.iconst(0, Type::I32);
    b.ret(Some(ok));
    b.finalize().expect("valid IR")
}

/// The same picture computed in Rust, to check the compiled one.
fn expected() -> String {
    let mut picture = String::new();
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let cx = column as f64 * (3.0 / WIDTH as f64) + -2.2;
            let cy = row as f64 * (2.4 / (HEIGHT - 1) as f64) + -1.2;
            let (mut x, mut y, mut n) = (0.0, 0.0, 0);
            while n < LIMIT && x * x + y * y <= 4.0 {
                (x, y) = (x * x - y * y + cx, x * y + x * y + cy);
                n += 1;
            }
            picture.push(match n {
                LIMIT => '#',
                9.. => '.',
                _ => ' ',
            });
        }
        picture.push('\n');
    }
    picture
}

pub(crate) fn main() {
    let obj = compile_module(vec![escape_time(), render()], &CompileOptions::default())
        .expect("compiles");
    assert_eq!(support::run("mandelbrot", &obj, None), expected());
}
