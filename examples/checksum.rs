//! A checksum loop that blitz compiles to faster code than `gcc -O2` does.
//!
//! cargo run --release --example checksum
//!
//! ```c
//! for (long i = 0; i < n; i++) {
//!     a = (a + p[i]) & 0xffff;
//!     b = (b + a) & 0xffff;
//! }
//! return b << 16 | a;
//! ```
//!
//! Every iteration waits for both masks of the one before it. The low 16 bits of a sum do
//! not depend on the bits above them. Blitz keeps the running totals unmasked and masks
//! them once, after the loop. The program times that against the same C built by `cc -O2`.

use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;

mod support;

const C: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <time.h>

uint32_t checksum(const uint8_t *p, long n);

__attribute__((noinline)) static uint32_t checksum_cc(const uint8_t *p, long n) {
    uint32_t a = 1, b = 0;
    for (long i = 0; i < n; i++) {
        a = (a + p[i]) & 0xffff;
        b = (b + a) & 0xffff;
    }
    return b << 16 | a;
}

static double best_ns(uint32_t (*f)(const uint8_t *, long), const uint8_t *p, long n) {
    double best = 1e18;
    for (int run = 0; run < 500; run++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        volatile uint32_t sink = f(p, n);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ns = (t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec);
        if (ns < best) best = ns;
        (void)sink;
    }
    return best;
}

int main(void) {
    static uint8_t data[65536];
    for (int i = 0; i < 65536; i++) data[i] = i * 31 + (i >> 8);
    for (long n = 0; n < 65536; n = n * 2 + 1)
        if (checksum(data, n) != checksum_cc(data, n)) return 1;

    double blitz = best_ns(checksum, data, 65536), cc = best_ns(checksum_cc, data, 65536);
    printf("64 KiB checksum: blitz %.1f us, cc -O2 %.1f us, %.2fx as fast\n",
           blitz / 1000, cc / 1000, cc / blitz);
}
"#;

fn checksum() -> Function {
    let mut b = FunctionBuilder::new("checksum", &[Type::I64, Type::I64], &[Type::I32]);
    let (data, len) = (b.params()[0], b.params()[1]);
    let (header, state) = b.create_block_with_params(&[Type::I64, Type::I32, Type::I32]);
    let (i, lo, hi) = (state[0], state[1], state[2]);
    let body = b.create_block();
    let increment = b.create_block();
    let exit = b.create_block();

    let start = b.iconst(0, Type::I64);
    let one = b.iconst(1, Type::I32);
    let zero = b.iconst(0, Type::I32);
    b.jump(header, &[start, one, zero]);

    b.set_block(header);
    let more = b.icmp(CondCode::Slt, i, len);
    b.branch(more, body, exit, &[], &[]);

    b.set_block(body);
    let mask = b.iconst(0xffff, Type::I32);
    let addr = b.elem_addr(data, i, 1);
    let byte = b.load(addr, Type::I8);
    let byte = b.zext(byte, Type::I32);
    let sum = b.add(lo, byte);
    let lo_next = b.and(sum, mask);
    let sum = b.add(hi, lo_next);
    let hi_next = b.and(sum, mask);
    b.jump(increment, &[]);

    // A block of its own, the way a frontend lowers the third part of a `for`.
    b.set_block(increment);
    let step = b.iconst(1, Type::I64);
    let i_next = b.add(i, step);
    b.jump(header, &[i_next, lo_next, hi_next]);

    b.set_block(exit);
    let sixteen = b.iconst(16, Type::I32);
    let high = b.shl(hi, sixteen);
    let result = b.or(high, lo);
    b.ret(Some(result));
    b.finalize().expect("valid IR")
}

pub fn main() {
    let obj = compile(checksum(), &CompileOptions::default(), None).expect("compiles");
    // The C program exits with 1 if the two checksums ever disagree.
    support::run("checksum", &obj, Some(C));
}
