//! Runs every example. Each checks its own output and panics if it is wrong.
#![allow(clippy::duplicate_mod)]

#[path = "../examples/basic.rs"]
mod basic;
#[path = "../examples/brainfuck.rs"]
mod brainfuck;
#[path = "../examples/checksum.rs"]
mod checksum;
#[path = "../examples/errors.rs"]
mod errors;
#[path = "../examples/hello.rs"]
mod hello;
#[path = "../examples/language.rs"]
mod language;
#[path = "../examples/mandelbrot.rs"]
mod mandelbrot;
#[path = "../examples/recursion.rs"]
mod recursion;
#[path = "../examples/sort.rs"]
mod sort;
#[path = "../examples/structs.rs"]
mod structs;
#[path = "../examples/tagged_enum.rs"]
mod tagged_enum;
#[path = "../examples/vectorize.rs"]
mod vectorize;

macro_rules! run {
    ($($example:ident),* $(,)?) => {
        mod run {
            $(#[test]
            fn $example() {
                let has_cc = std::process::Command::new("cc").arg("--version").output();
                if has_cc.is_ok() {
                    super::$example::main();
                }
            })*
        }
    };
}

run!(
    basic,
    brainfuck,
    checksum,
    errors,
    hello,
    language,
    mandelbrot,
    recursion,
    sort,
    structs,
    tagged_enum,
    vectorize
);
