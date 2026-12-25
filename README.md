<div align="center">

<img src="logo.svg" width="144" alt="Blitz logo">

# Blitz

**An optimizing compiler backend in Rust, for x86-64 Linux and nothing else.**

[![crates.io](https://img.shields.io/crates/v/blitzgen?style=flat-square)](https://crates.io/crates/blitzgen)
[![docs.rs](https://img.shields.io/docsrs/blitzgen?style=flat-square)](https://docs.rs/blitzgen)
![license](https://img.shields.io/crates/l/blitzgen?style=flat-square)

</div>

Writing a language or a DSL compiler? Build your functions
with blitz's IR and get back an ELF object file that links with `cc` like any other.
Blitz does the optimizing, the instruction selection and the register allocation. It is
all Rust, with three direct dependencies and no LLVM to install.

On its own set of 40 small benchmark programs, the code it generates takes **34% fewer cycles
than `gcc -O2`** and 13% fewer than `clang -O2`. The set flatters it: of the 12 programs added
last, picked for what the others lacked, four are faster than gcc's because blitz vectorizes
them, and one because blitz turns a CRC into table lookups. On the other seven blitz takes 2%
more cycles than gcc and 1% more than clang.

## Quick start

```console
$ cargo add blitzgen
```

```rust
use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::types::Type;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // fn add(a: i64, b: i64) -> i64 { a + b }
    let mut b = FunctionBuilder::new("add", &[Type::I64, Type::I64], &[Type::I64]);
    let p = b.params().to_vec();
    let sum = b.add(p[0], p[1]);
    b.ret(Some(sum));

    let obj = compile(b.finalize()?, &CompileOptions::default(), None)?;
    obj.write_to(std::path::Path::new("add.o"))?;
    Ok(())
}
```

Call it from C:

```c
// main.c
#include <stdio.h>
long add(long a, long b);
int main(void) { printf("%ld\n", add(40, 2)); }
```

```console
$ cargo run
$ cc main.c add.o -o demo && ./demo
42
```

## What it is good at

Here is a checksum loop, a simpler relative of Adler-32:

```c
for (long i = 0; i < n; i++) {
    a = (a + p[i]) & 0xffff;
    b = (b + a) & 0xffff;
}
```

<table>
<tr><th>blitz: 1.44 cycles a byte</th><th>gcc -O2: 3.00 cycles a byte</th></tr>
<tr><td>

```asm
loop:
    movzx  rax, BYTE PTR [rdi+r8]
    add    edx, eax
    lea    r8, [r8+1]
    add    ecx, edx
    cmp    r8, rsi
    jl     loop
```

</td><td>

```asm
loop:
    movzx  ecx, BYTE PTR [rdi]
    add    rdi, 1
    add    edx, ecx
    movzx  edx, dx
    add    eax, edx
    movzx  eax, ax
    cmp    rsi, rdi
    jne    loop
```

</td></tr>
</table>

gcc cuts both totals to 16 bits on each pass. The next pass has to wait for that. Blitz
sees that the low 16 bits come out the same either way. It masks once, after the loop.
That makes it 2.1 times as fast as `gcc -O2` and `-O3`, and 1.4 times as fast as `clang -O2`
and `-O3`. Time it on your machine with `cargo run --release --example checksum`.

This loop was picked because blitz wins it. [Below](#how-fast-is-the-generated-code) are
all the benchmarks, including the ones it loses.

## Examples

Each one is a single file that builds IR, links it, runs it and checks the result. Start
one with `cargo run --example hello`. Add `-- --asm` to see the machine code.

| Example | What it shows |
|---|---|
| [`hello`](examples/hello.rs) | A whole program without any C: strings and calling libc |
| [`basic`](examples/basic.rs) | Several functions in one object, a `select` and a loop |
| [`jit`](examples/jit.rs) | Compiling a function and calling it in the same process, with no linker |
| [`language`](examples/language.rs) | **A small language from source text to machine code**, with `while`, `if` and calls |
| [`brainfuck`](examples/brainfuck.rs) | A Brainfuck compiler that leaves all the optimizing to blitz |
| [`mandelbrot`](examples/mandelbrot.rs) | Floating point and nested loops, drawn in ASCII |
| [`structs`](examples/structs.rs) | An array of C structs, updated in place |
| [`tagged_enum`](examples/tagged_enum.rs) | A Rust-style enum and a `match` that returns a value |
| [`sort`](examples/sort.rs) | Insertion sort on a C array |
| [`recursion`](examples/recursion.rs) | Recursion, and 100 million tail calls that use no stack |
| [`vectorize`](examples/vectorize.rs) | A byte loop that comes out as SSE2, 16 bytes at a time |
| [`branches`](examples/branches.rs) | An `if` / `else if` inside a loop, done four elements at a time with masks |
| [`closed_form`](examples/closed_form.rs) | A recursive sum that becomes a formula: a billion steps for the price of one |
| [`checksum`](examples/checksum.rs) | The loop above, timed against your C compiler |
| [`kernel`](examples/kernel.rs) | A kernel that boots in QEMU and prints to the serial port |
| [`errors`](examples/errors.rs) | What you get back when the IR is malformed |

[`docs/ir.md`](docs/ir.md) is the guide to the IR behind them.

## How fast is the generated code?

CPU cycles relative to each compiler at `-O2`, on a Ryzen 9 7940HS (Zen 4). Lower is better.
Below 1.00, blitz is faster. The first 24 programs are the ones blitz was tuned on.

| | vs gcc 14.2 | vs clang 23.1 |
|---|:---:|:---:|
| **Geometric mean, all 40** | **0.66** | **0.87** |
| The first 24 | 0.72 | 0.89 |
| The last 12 | 0.62 | 0.84 |
| The last 12 without the four blitz vectorizes and the CRC | 1.02 | 1.01 |
| Best | 0.14 | 0.19 |
| Worst | 1.16 | 1.36 |

<details>
<summary>All 40 programs</summary>

| Program | vs gcc | vs clang |
|---|:---:|:---:|
| `blend_pixels` | 0.14 | 0.19 |
| `min_max` | 0.25 | 0.84 |
| `particles` | 0.29 | 0.96 |
| `call_inlinable` | 0.30 | 0.35 |
| `best_position` | 0.32 | 0.48 |
| `crc_bits` | 0.32 | 1.23 |
| `array_stride` | 0.33 | 0.79 |
| `tail_recursion` | 0.37 | 1.13 |
| `branchy_filter` | 0.43 | 0.92 |
| `bitscan` | 0.43 | 0.94 |
| `clamp` | 0.46 | 0.99 |
| `matmul_arg` | 0.54 | 0.74 |
| `early_exit` | 0.56 | 1.36 |
| `byte_copy` | 0.58 | 0.39 |
| `accum_pair` | 0.60 | 0.85 |
| `nested_carried` | 0.66 | 1.24 |
| `heat_grid` | 0.67 | 1.05 |
| `global_random` | 0.72 | 0.81 |
| `histogram` | 0.77 | 0.97 |
| `state_machine` | 0.80 | 0.60 |
| `call_in_pressure` | 0.81 | 1.03 |
| `mixed_width` | 0.89 | 0.92 |
| `matmul_rt` | 0.90 | 0.70 |
| `transpose` | 0.95 | 1.16 |
| `queens` | 0.97 | 0.98 |
| `read_numbers` | 0.98 | 0.91 |
| `edit_distance` | 0.98 | 1.06 |
| `call_hot` | 1.00 | 1.00 |
| `int_divide` | 1.00 | 1.00 |
| `float_convert` | 1.00 | 1.01 |
| `struct_fields` | 1.00 | 1.04 |
| `hash_mix` | 1.00 | 1.09 |
| `float_reduce` | 1.01 | 0.97 |
| `hash_table` | 1.01 | 1.03 |
| `tree_walk` | 1.02 | 0.77 |
| `sort_search` | 1.05 | 0.70 |
| `pointer_chase` | 1.05 | 1.05 |
| `sieve` | 1.08 | 1.14 |
| `big_multiply` | 1.15 | 1.24 |
| `funnel_mix` | 1.16 | 1.16 |

</details>

These programs are small and were written for this project. Expect different results on
your code. Most of them also mask their running totals, a pattern blitz optimizes and
gcc does not, which accounts for about 6% of the average. Part of `byte_copy`'s lead is
where its loop happens to land in memory. `bash tests/run_perf.sh`
reproduces the table on your machine.

## Why only x86-64?

A portable backend has to describe `lea`, flags, two-operand instructions and addressing
modes in terms every target shares. Blitz works with them directly.

Each value lives in an *e-graph*, a structure that holds many equivalent ways to compute
the same thing. `x * 5` sits there as a multiply and as an `lea`, side by side. A cost
model picks between them. Optimizing and choosing instructions are one step. Neither
undoes the other's work.

Around that, blitz has:

- **Loops:** invariant code motion, strength reduction, loop rotation, and an SSE2
  vectorizer for sums, the largest or smallest element, interleaved records, outer loops, bytes
  computed at a wider size, floats, and `if`s that choose a value or guard a store. Float
  results are the scalar loop's to the last bit. Short inner loops are unrolled. A loop that
  only counts and sums becomes its formula. A chain of shifts and xors, such as a CRC's
  eight steps per byte, is read from two small tables. When a loop reads one
  pointer argument and writes through another, a check on entry picks the vector loop
  unless the two overlap.
- **Whole functions:** inlining, constant propagation, if-conversion, tail calls (a
  function's call to itself becomes a loop), and removal of redundant loads and stores.
- **Registers:** a graph-colouring allocator that works across the whole function and
  splits or recomputes values before spilling them.

## Can I trust the output?

Blitz is young. An optimizer this aggressive will have bugs left. There are no known
miscompiles today. To find the next one, each change to the generated code
runs through:

- test programs compiled at `-O0`, at `-O1` and by the system C compiler, with the results
  compared. `-O0` has its own simpler register allocator. A bug in one shows up as a
  disagreement;
- randomly generated programs whose correct output is known in advance;
- a checker that inspects the IR after every pass and then the final machine code. You can
  turn it on for your own code with `BLITZ_VERIFY=1`.

If you hit wrong code, please [open an issue](https://github.com/edg-l/blitz/issues) with
the IR or a small program that shows it.

## What it supports

| | |
|---|---|
| **Platform** | x86-64 Linux, ELF object files. System V calling convention, and the Windows one per function |
| **Types** | 8 to 64-bit integers, 128-bit sums and products in two registers, `f32`, `f64`; pointers are 64-bit integers; structs and tagged enums live in memory |
| **Instructions** | x86-64 with SSE2, and `popcnt`, `lzcnt`, BMI1, BMI2, some of SSE4.1, and AVX2 in vectorized loops where `cpu` allows them |
| **Memory** | Volatile and atomic accesses, fences, thread-local variables, stack space sized at run time |
| **Low level** | Interrupt handlers, port access and other single instructions, inline machine code, sections and alignment per symbol, and code without a red zone or SSE for kernels |
| **Debugging** | Unwind tables always; DWARF 5 source lines, functions, inlined calls and, in unoptimized code, variables, for a frontend that describes them |
| **Levels** | `-O1` by default; `CompileOptions::o0()` skips the optimizer |
| **Linking** | Position-independent code for shared libraries; local, weak and hidden symbols |
| **Not yet** | Variables in the debug info of optimized code |
| **Not planned** | Other architectures |

Compile time still trails the big compilers: a generated 6,048-line C file takes 0.19 s,
against 0.13 s for `gcc -O2` and 0.10 s for `clang -O2`. That build of blitz had its
internal assertions switched on.

You need Rust 1.88 or newer and a linker such as `cc` for the object files.

The [changelog](CHANGELOG.md) lists what each release changed.

## Contributing

`cargo test --workspace` runs the unit tests. `bash tests/gates.sh` runs everything a
change has to pass. The [roadmap](docs/WORKING-NOTES.md) says what is next. The
[code layout](docs/LAYOUT.md) says where things live. The
[measurements](docs/MEASURED.md) record each idea tried so far, including the ones that
lost. The repo also contains `tinyc`, a small C compiler that exists to test the backend.

## License

[Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Contributions are
accepted under the same terms.
