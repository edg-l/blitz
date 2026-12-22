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
all Rust: no LLVM to install, and three direct dependencies.

On its own set of 24 small benchmark loops, the code it generates runs **level with
`gcc -O2`**. `clang -O2` is still ahead, by 28%.

## Quick start

```console
$ cargo add --git https://github.com/edg-l/blitz blitzgen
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

This is all of the code in `add.o`, with the addition done by the addressing unit:

```asm
add:
    lea    (%rdi,%rsi,1),%rax
    ret
```

The git version is the one described here. The `0.1.0` release on crates.io is from
August 2026 and runs this example too, but it predates the vectorizer and most of the
loop optimizations.

**Next steps**

- [`docs/ir.md`](docs/ir.md) is the guide to the IR: branches, loops, memory, structs,
  tagged enums and calls, each with a worked example.
- [`examples/basic.rs`](examples/basic.rs) puts five functions in one object with
  `compile_module`, which also inlines between them. Run it with
  `cargo run --example basic`.

## How fast is the generated code?

CPU cycles relative to each compiler at `-O2`, on a Ryzen 5 5600. Lower is better, and
below 1.00 blitz is faster.

| | vs gcc 14.2 | vs clang 21.1 |
|---|:---:|:---:|
| **Geometric mean, 24 loops** | **1.01** | **1.28** |
| Best | 0.58 | 0.74 |
| Worst | 1.23 | 3.56 |

<details>
<summary>All 24 loops</summary>

| Loop | vs gcc | vs clang |
|---|:---:|:---:|
| `early_exit` | 0.58 | 1.32 |
| `accum_pair` | 0.74 | 1.16 |
| `mixed_width` | 0.87 | 1.01 |
| `call_inlinable` | 0.89 | 0.90 |
| `nested_carried` | 0.97 | 1.68 |
| `array_stride` | 1.00 | 3.20 |
| `call_hot` | 1.00 | 1.00 |
| `call_in_pressure` | 1.00 | 1.44 |
| `funnel_mix` | 1.00 | 1.00 |
| `histogram` | 1.00 | 1.22 |
| `state_machine` | 1.00 | 0.81 |
| `int_divide` | 1.01 | 1.01 |
| `float_convert` | 1.02 | 1.04 |
| `pointer_chase` | 1.02 | 1.06 |
| `bitscan` | 1.05 | 2.33 |
| `hash_mix` | 1.08 | 1.01 |
| `transpose` | 1.08 | 1.28 |
| `matmul_rt` | 1.09 | 0.74 |
| `tail_recursion` | 1.13 | 3.56 |
| `float_reduce` | 1.14 | 1.09 |
| `struct_fields` | 1.16 | 1.22 |
| `byte_copy` | 1.17 | 0.77 |
| `sort_search` | 1.22 | 1.21 |
| `branchy_filter` | 1.23 | 3.22 |

</details>

These loops are small and were written for this project, so expect different results on
your code. Most of them also mask their running totals, a pattern blitz optimizes and
gcc does not, which accounts for about 6% of the average. `bash tests/run_perf.sh`
reproduces the table on your machine.

## Why only x86-64?

A portable backend has to describe `lea`, flags, two-operand instructions and addressing
modes in terms every target shares. Blitz works with them directly.

Each value lives in an *e-graph*, a structure that holds many equivalent ways to compute
the same thing. `x * 5` sits there as a multiply and as an `lea`, side by side, and a cost
model picks between them. Optimizing and choosing instructions are one step, so neither
undoes the other's work.

Around that, blitz has:

- **Loops:** an SSE2 vectorizer that handles sums, interleaved records and outer loops,
  plus invariant code motion, strength reduction and loop rotation.
- **Whole functions:** inlining, constant propagation, if-conversion, tail calls, and
  removal of redundant loads and stores.
- **Registers:** a graph-colouring allocator that works across the whole function and
  splits or recomputes values before spilling them.

## Can I trust the output?

Blitz is young, and an optimizer this aggressive will have bugs left. There are no known
miscompiles today. To find the next one, every change to the generated code
runs through:

- test programs compiled at `-O0`, at `-O1` and by the system C compiler, with the results
  compared. `-O0` has its own simpler register allocator, so a bug in one shows up as a
  disagreement;
- randomly generated programs whose correct output is known in advance;
- a checker that inspects the IR after every pass and then the final machine code. You can
  turn it on for your own code with `BLITZ_VERIFY=1`.

If you hit wrong code, please [open an issue](https://github.com/edg-l/blitz/issues) with
the IR or a small program that shows it.

## What it supports

| | |
|---|---|
| **Platform** | x86-64 Linux, System V calling convention, ELF object files |
| **Types** | 8 to 64-bit integers, `f32`, `f64`; pointers are 64-bit integers; structs and tagged enums live in memory |
| **Instructions** | Baseline x86-64 with SSE2; no AVX or BMI yet |
| **Levels** | `-O1` by default; `CompileOptions::o0()` skips the optimizer |
| **Not yet** | Debug info, unwind tables, position-independent code, thread-local storage, atomics, inline assembly |
| **Not planned** | Other architectures |

Compile time still trails the big compilers: a generated 6,048-line C file takes 0.30 s,
against 0.16 s for `gcc -O2` and 0.10 s for `clang -O2`. That build of blitz had its
internal assertions switched on.

You need Rust 1.88 or newer, and a linker such as `cc` for the object files.

## Contributing

`cargo test --workspace` runs the unit tests, and `bash tests/gates.sh` runs everything a
change has to pass. The [roadmap](docs/WORKING-NOTES.md) says what is next, the
[code layout](docs/LAYOUT.md) says where things live, and the
[measurements](docs/MEASURED.md) record every idea tried so far, including the ones that
lost. The repo also contains `tinyc`, a small C compiler that exists to test the backend.

## License

[Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Contributions are
accepted under the same terms.
