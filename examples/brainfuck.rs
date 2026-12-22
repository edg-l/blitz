//! A Brainfuck compiler: eight commands in, a native program out.
//!
//! cargo run --example brainfuck
//!
//! The translation is naive on purpose. Every `+` is a load, an add and a store. Each
//! `>` is an add of its own. Forwarding and dead store elimination turn `++++++++` into one
//! addition. The frontend does not have to.

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;

mod support;

const HELLO: &str = "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.
                     <-.<.+++.------.--------.>>+.>++.";

const C: &str = "
void program(unsigned char *tape);
int main(void) { static unsigned char tape[30000]; program(tape); }
";

fn translate(source: &str) -> Function {
    let mut b = FunctionBuilder::new("program", &[Type::I64], &[]);
    // The tape pointer. A block that starts or ends a loop takes it as a parameter.
    let mut cell = b.params()[0];
    let mut open_loops = Vec::new();

    for command in source.chars() {
        match command {
            '>' => cell = b.offset(cell, 1),
            '<' => cell = b.offset(cell, -1),
            '+' | '-' => {
                let old = b.load(cell, Type::I8);
                let by = b.iconst(if command == '+' { 1 } else { -1 }, Type::I8);
                let new = b.add(old, by);
                b.store(cell, new);
            }
            '.' => {
                let byte = b.load(cell, Type::I8);
                let byte = b.zext(byte, Type::I32);
                b.call("putchar", &[byte], &[Type::I32]);
            }
            ',' => {
                let byte = b.call("getchar", &[], &[Type::I32])[0];
                let byte = b.trunc(byte, Type::I8);
                b.store(cell, byte);
            }
            '[' => {
                let (header, at_header) = b.create_block_with_params(&[Type::I64]);
                let body = b.create_block();
                let (exit, at_exit) = b.create_block_with_params(&[Type::I64]);
                b.jump(header, &[cell]);

                b.set_block(header);
                let byte = b.load(at_header[0], Type::I8);
                let zero = b.iconst(0, Type::I8);
                let more = b.icmp(CondCode::Ne, byte, zero);
                b.branch(more, body, exit, &[], &[at_header[0]]);

                b.set_block(body);
                cell = at_header[0];
                open_loops.push((header, exit, at_exit[0]));
            }
            ']' => {
                let (header, exit, at_exit) = open_loops.pop().expect("`]` without a `[`");
                b.jump(header, &[cell]);
                b.set_block(exit);
                cell = at_exit;
            }
            _ => {}
        }
    }
    assert!(open_loops.is_empty(), "`[` without a `]`");
    b.ret(None);
    b.finalize().expect("valid IR")
}

pub(crate) fn main() {
    let obj = compile(translate(HELLO), &CompileOptions::default(), None).expect("compiles");
    assert_eq!(support::run("brainfuck", &obj, Some(C)), "Hello World!\n");
}
