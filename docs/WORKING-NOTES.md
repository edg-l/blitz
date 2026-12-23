# Roadmap and working notes

The one plan: where blitz stands, what is next in order, and how to work. Forward-looking
only. Finished work is deleted from here; what it measured is in `docs/MEASURED.md`,
and what is settled is in `docs/DECISIONS.md`.

**Picking this up**: read this file, take the first open item, and do its "first" line.
Nothing else is needed to start, except `docs/REGALLOC.md` before touching the
allocator, the splitter or block parameters, and `docs/DEBUGGING.md` when an answer is
wrong.

## Where it stands

- **`x0.85` against `gcc -O2` (14.2), `x1.12` against `clang -O2` (23.1)**: cycles, geomean over
  the 40 `live` kernels (`bash tests/run_perf.sh`), on the OMEN laptop (Zen 4 Ryzen 9 7940HS).
  By when they were added, against gcc and clang: the first 24 `x0.80` and `x1.00`; `matmul_arg`,
  `global_random`, `clamp` and `min_max` `x0.59` and `x1.03`; the last 12 **`x1.11` and `x1.48`**. Those 12
  were chosen for what the others lacked, before anything was timed, and began at `x1.25` and `x1.67`: that is the
  fairest guess at code nobody tuned for. Compare a new figure only with one over the same kernels.
  Worst against gcc: `blend_pixels` (`x1.80`), `tree_walk` (`x1.29`), `struct_fields` (`x1.28`), `edit_distance` (`x1.27`),
  `read_numbers` (`x1.17`). Worst against clang: `particles` (`x3.67`), `crc_bits` (`x2.99`), `blend_pixels` (`x2.40`),
  `nested_carried` (`x1.81`), `tail_recursion` (`x1.78`), `heat_grid` (`x1.61`).
  gcc 16.2 averages the same `x0.80` over those 24 (`PERF_CC="gcc gcc-16 clang"`), but beats blitz where 14.2 did not:
  `float_convert` (`x1.13`), `call_in_pressure` (`x1.09`), `state_machine` (`x1.06`).
  `byte_copy`'s `x0.63` against gcc is partly where its loop landed (`docs/MEASURED.md`).
  The README's table and most of `docs/MEASURED.md` are from a Zen 3 Ryzen 5 5600 and clang 21: compare
  a new timing only with one from the same machine.
- **Faster than gcc on these kernels is not faster than gcc.** They are small, they are
  ours, and most mask their totals to stay clear of overflow, which blitz optimizes
  and gcc does not. That alone is worth 5.9% here.
- **The e-graph earns its place as the instruction selector**, not yet as a source of
  speed gcc cannot reach. Better choices of form and order were searched exhaustively
  and are worth 2.0% to 2.2%, under the 3% set for building on it.
- Every gate is green (`tests/gates.sh --full`); codesize baselines are current.
- **Compile time**: the 6048-line `~/.cache/blitz-perf/inputs/big.c` takes
  0.22s at `-O1`. The profile is flat: SCCP, the rewrite, linearization and allocation
  at about 10% each, no function above about 4% itself. `tests/run_scaling.sh` is the gate:
  it compiles 100 loops and 200 loops in one function and fails when the second costs more
  than `x2.3`. It sees a table rebuilt per loop, and not a pass that is slow but linear,
  so count `perf stat -e instructions:u` on `big.c` after adding a pass.
  What still grows faster than the function is the allocator: the splitter's pressure
  scan (`pressure_of`), `route_to_slots` and the interference graph, all over sets as wide
  as the function. `bash tests/profile.sh <src> [flags]` is the way in; it symbolizes with
  `--no-inline`, because the inlined frames perf otherwise reports credit the wrong pass.

## Roadmap

A known bug comes before any item here. In order: the features a real program or kernel needs
come first, then speed, then what waits for a use.

### Features

1. **Atomics: what is left.** `EffectfulOp::Sync` has every access sequentially consistent. *First*:
  fetch-and-and, or and xor: `lock and` and its kin where nobody reads the old value, a
  compare-exchange loop where somebody does. Then an exchange or add whose result is unread
  (`lock add`), and weaker orders, where a release store is a plain `mov` in place of an
  `xchg`.

2. **Debug info: what is left**, each only when someone needs it. `tinyc -g` has backtraces, lines
  and inlined calls at both levels, and variables with their types at `-O0`.
  - **Variables at `-O1`.** *First*: a mark in the CFG, "`x` is this class from here on", for
    parameters and scalars. A class survives every rewrite, so the rules need nothing. The mark
    must not keep a value alive, or `-g` changes the code. The inliner and the loop passes copy
    or drop marks, and a dropped one ends the variable's range ("optimized out"). The allocator
    reports where each value is over time, for location lists, and the machine-code passes must
    keep that true. `run_variables.sh` can check it: "optimized out" passes, a wrong value fails.
  - Types tinyc has no use for: variants for tagged enums, unions, typedefs.
  - Columns in the line table, for stepping within a line.

3. **Bare-metal code: what is left**, each only when a program needs it. `tests/kernel/kernel.c`
  boots under QEMU in the top 2 GiB, takes interrupts and prints. Code reaches everything
  relative to RIP, so it needs no kernel code model to run there. `asm` statements have no
  `asm goto`, no operand in an XMM register and one result in a register (tinyc stores the
  others to a slot).

4. **Thread-local variables: what is left.** `thread_local_addr` has the two models a program
  needs. The two for shared libraries need position-independent code first.

### Speed

Two threads run through it: close the gaps where the cause is known, and find
where one target and one e-graph can do what gcc and clang do not.

5. **What the last twelve kernels lose to gcc**, scalar code against scalar code. Seen in the hot
  loops, not yet timed by hand:
  - `edit_distance`: the inner loop reloads its limit from the stack every round while the constants 0
    and 1 hold registers, and its test stays at the top with a jump back. A compare of two bytes also
    becomes 0 or 1 through a `cmovne`, not `setne`.
  - `tree_walk`: `==` then `<` on the same two values is two `cmp`s in two blocks, though the flags
    survive the fallthrough. gcc also loads both children and picks one with a `cmov`, which is safe
    because they are fields of one struct already read.
  *First*: `edit_distance`: read `BLITZ_DEBUG=split` for `distance` and find what chose the limit over the
  constants to spill.
  Where a hot loop is slower than its instructions explain, try another order before anything else
  (`docs/MEASURED.md`, "What the processor does that no manual says"). `mixed_width` and `call_in_pressure` each
  have an order worth 16%, not explained yet.

6. **A machine model for the scheduler.** The list scheduler ranks by operands freed and by path
  length, counts every operation as one step and knows no units, so it cannot see why one order of a
  loop takes 3.73 cycles and another 2.08. The design, each part of use without the next:
  - **One table** in `src/x86/`: for each machine operation its latency, its units and the slots it takes,
    from the Zen 3 guide's appendix A. A processor is one value of that type: the table, the queues and the
    dispatch limits. `egraph/cost.rs` and `compile/latency.rs` hold latencies of their own today
    and read the table instead.
  - **One simulation** of a loop body over that table, which returns cycles a round. Nothing about a
    processor is written in it. Its tests are measured loops, so a wrong table fails a test.
  - **A wider region.** The scheduler sees the whole body of a small innermost loop, blocks and stores
    included, and `barrier.rs` says what may cross a store. Today the counter's step cannot pass
    the store before it, which is what `blend_pixels` needs (3.73 to 2.08 cycles a round).
  - **The scheduler ranks by the simulation** in those loops, and by its present rules elsewhere.
  Known: AMD's dispatch limits and that the queue is picked at dispatch. Unknown: how it is picked. The
  best simulated rule is off by 0.37 cycles (`docs/MEASURED.md`, "The same instructions in another order").
  *First*: the table and the wider region, which are right whatever the rule is. Then the rule:
  measure one operation at each slot of a loop with the per-queue counters
  (`de_dis_dispatch_token_stalls2.int_sch0..3`), fit on half the loops and test on the rest. The last part is
  built only if it then tells the fast orders of `mixed_width` and `call_in_pressure` from the slow ones.
  Programs: `~/.cache/blitz-perf/unit-position/`. Documents: `~/dev/cpu-refs/README.md`.

7. **Programs that are not ours.** Every number above is from kernels written for this
  project. *First*: pick 5 to 10 small public C programs tinyc can compile, or nearly, and
  add them to the ranking as a separate corpus.

8. **Vectorizer: what is left.** Legality is one rule
  (`compile::dependence::overlap_checks`), pointers that may overlap are compared on entry
  (`overlap_checks`) when both move at one speed, records are access groups, any
  add/and/or/xor reduction chain is recognized and 32-bit lanes multiply.
  An `if` becomes a mask (`vectorize/flatten.rs`), and a store in one arm puts back what was there. Still refused:
  a store under an `if` with no `else` through a pointer (the memory may be read-only, or another
  thread's; a masked store needs AVX), a load there that nothing outside it repeats, a way out of the loop, a compare of 64-bit values (SSE2 has
  none), a store at a stride no interleave
  covers (`transpose`'s column walk, 128 bytes, which `gcc -O2` and `clang -O2`
  leave scalar too), an access running against the counter (`a[n - i]`, which
  needs its lanes reversed with `pshufd`), a value that is not
  lane-wise (division, a load through an index array), recurrences that are not reductions,
  and two pointers that may overlap and move at different strides.
  A second accumulator is worth 6% to 11% on a plain sum in clang's code and 32% on `min_max`
  (11.4M to 7.8M cycles by hand), whose step waits three operations on the last one. Bodies are copied
  for loops of constant length only: one with a length known at run time needs a loop for
  the vectors left over.
  Outer loops holding one inner loop are done too (`vectorize/outer.rs`),
  with the inner loop storing nothing and every load apart from every store, proved or
  compared as ranges on entry (`vectorize/ranges.rs`). Not reachable yet: the position of the largest, whose choice reads another total, and a largest of 64-bit
  or floating-point values. An outer loop's chains still have
  to be free of branches.
  Baseline x86-64 throughout; v2/v3/v4 and `native` follow as target levels.
  A counter can be signed, unsigned or run until it meets its limit, and can end at a value
  known only at run time. Refused: a runtime limit counted down to.
  Also refused, each now with a kernel: floating-point stores (`heat_grid`, `particles`), and bytes
  computed in wider lanes and narrowed again (`blend_pixels`).
  *First*: a second accumulator for a loop of runtime length, which needs a loop for the
  one vector left over.

### Small, each measured or seen once

- `if (c & 1)` compiles to `mov eax, c; and eax, 1; test eax, eax; jne` (`crc_bits`) where
  `test c, 1; jne` says it. A bitwise CRC-32 has it eight times per byte once its inner loop
  is unrolled, and clang is `x1.44` ahead there. *First*: find which use of `and` keeps its
  value alive beside the flags, with `BLITZ_DEBUG=waste` on `tests/lit/bench/crc32.c`.
- A formula's trip count reaches its uses as `lea r8d, [rdi]`, a copy that costs a register,
  where the count is the counter's own start (`tail_recursion`'s `main`).
- `compile::closed_form` refuses `i <= n` with `n` unknown, which never ends for the largest
  `n`. C rules that input out for a signed counter and the IR has no way to say so (`nsw`).
- A zeroing loop gcc turns into `rep stos` (`state_machine`'s `kept[i] = 0`).
- An `and 0xff` before a byte store, which the store's truncation makes redundant.
- A byte load widened into a different register: `movzx ecx, byte [m]; ...; movzx eax, cl`.
  `emit::dead_inst` drops the second only when both name one register, so the two
  values would have to be coalesced.
- `cmp` of the same operands twice in `mixed_width`'s inner loop, with an `lea` between
  that writes no flags.
- A 64-bit store of a small constant through a register (`tests/lit/asm/store_imm.c`).
- A byte or word updated in place: `emit::mem_fold` leaves three instructions because
  the flags differ.
- `compile::carry` proves its preheader load safe only inside a stack slot, so an array
  behind a pointer keeps reloading what it stored. Guard the first load with the loop's
  own entry test instead.
- The scheduler can put an `add` between a `sub` and the `cmov` reading its flags, and
  `flags_remat` then emits a `cmp` of the same operands.
- `BLITZ_DEBUG=waste` lists what is left over the `live` kernels: mostly register copies
  whose value could have been computed in place, and loops closed by a `jmp`.
- `BLITZ_VERIFY` does not check that loads and stores keep their order.
- `compare_perf.sh` cannot tell a slower loop from the same loop at a worse address. When
  the hot loop's bytes are identical, time it at several offsets and say so.
- `tests/mutants.py` lists about 320 conditions no test program ever turns. Most are shape
  checks (`children.len()`). Worth a program each: `lsr::safe_bound`'s refusals, a record field
  that straddles an element (`vectorize/group.rs`, `groups_of`), and the shapes
  `vectorize/outer.rs` turns away.
- The splitter may pick an ALU pair VReg as a victim: correct, possibly wasteful.

Not on this list: spill traffic. 28 of the 1022 innermost-loop instructions over the
`live` kernels touch the stack, and removing 18 of them moved no cycles.

### Ideas, unmeasured

- **A hunt that learns.** Mutate the saved programs in `tests/fuzz/corpus/` and `tests/lit/`,
  which start nearer to trouble than a new program. Or keep any random IR function that
  reaches new compiler code and mutate it further; `irfuzz` runs in one process, so it is
  the place to start. Judge either the way `docs/MEASURED.md` judged `BLITZ_STRESS`: put
  fixed bugs back and count catches. Worth it once `tests/hunt.sh` stops finding things.

Not scheduled. The first step for any of them is to measure what it is worth.

- Why swapping two independent instructions moves a tight loop 6.5%. `llvm-mca` does not
  see it. Knowing would reopen choosing form and order together, worth 7% to 8% on three
  kernels.
- Memory analysis across blocks (memory SSA): forwarding, DSE and dead-load
  elimination are intra-block. Count what they decline for want of it first. A
  call also clobbers every stack slot, including ones whose address never escapes.
- The loop index and its zero extension in one register: needs Chaitin's move rule
  (a copy's two ends do not interfere) and a proof that the index's upper half is
  zero. The `mov r32,r32` left there is eliminated at rename, so expect little.
- Narrowing by width, `(min_bits, signed)` per class: `(uint8_t)x + 1` need not
  promote to `i32`. Needs a cost model that sees the critical path.
- `nsw`/`nuw` op flags, a prerequisite for the signed rewrites `docs/DECISIONS.md`
  rejects. Count how often their patterns occur first.
- Rematerializing long-lived constants instead of holding a register: one
  `Iconst(3)` can span twenty blocks. A splitter pre-pass at cross-block uses was
  sound but its segment points went stale when coalescing moved instructions;
  re-emitting per block failed 62 lit tests. `StackAddr`/`GlobalAddr` defeat
  `build_mem_addr`'s folding, and a terminator use needs a copy at block end.
- The splitter's victim choice (`split::score_victim`) cannot tell a value read
  twice from one read twenty times. The Chaitin ratio is closed: 35 regressed
  codesize rows against 12, tried three times.
- Allocator: hints for return and argument registers, splits at loop boundaries,
  more remat shapes, per-parameter precoloring in blocks that call.
- Branch layout beyond loops: a diamond's arms are ordered by RPO position.
- A `subsume` marker so an isel rule's result replaces the generic node.
- `bt`, `popcnt`, `bswap`, BMI and carry chains: blocked on tinyc having no
  builtins or idiom that reaches them, and BMI on a CPU feature setting.
- Correctness: an audit for facts derived in two places; `gen_c.py` generating structs, which would also let the corpus price
  offset-aware alias analysis.
- Diagnostics, built when an absence next costs a session: `f0:v14` instead of a
  bare `v14` in dumps, a `BLITZ_DEBUG=spill` category (read the choice off the
  list the colouring ran on, not off the result).
- `static` functions kept in a separate compilation, because `ir::Function`
  carries no visibility.
- tinyc, only where it blocks an experiment: `switch` and jump tables, variadic
  definitions, SysV struct passing, `sizeof(expr)`.
- DWARF, wanted eventually; `docs/DECISIONS.md` says what it constrains now.
- Tidying: comments in `egraph/cost.rs` naming a `Balanced` goal that no longer exists.

### Later

- **Windows programs**, once blitz has a use there. The convention is in (`CallConv::Win64`), and
  machine code needs nothing else. *First*: a COFF object writer beside `emit/elf.rs`, the
  convention as a default of the whole module, and a stack probe for frames over a page,
  linked with `lld-link` or mingw and run under Wine. Then unwind tables in `.pdata` and `.xdata`,
  which allow fewer shapes of prologue and epilogue than DWARF does. tinyc needs a target
  setting: `long` has 32 bits there, and a struct by value follows other rules. Thread-local
  variables and CodeView debug info can wait. It is a second platform to test with every change.

## How to work

**Before building an optimization, measure what it could be worth.** Edit the C by hand,
force the form (`BLITZ_FORCE`), or patch the binary, and time that. It costs minutes, and
it has killed more ideas than implementing them has. Under 3% over the kernels it is aimed
at, record it and move on.

**When a form that should win loses, read the code first.** Two copy bugs made `cmov`
conversion look 14.5% slower; with them fixed it was a gain.

**One change per measurement.** Moving code by a few bytes can swing a kernel by 10% to 50%
on its own. Read `stalled-cycles-frontend` beside cycles, and shift the code
(`tests/explore_forms.py` does) before believing a surprise.

| to answer | run |
| --- | --- |
| Is everything still right? | `CARGO="cargo gc" bash tests/gates.sh [--full]`, before every commit; `--full` adds the fuzz sweep |
| Are there bugs nobody has hit yet? | `bash tests/hunt.sh [minutes] [programs\|passes\|ir\|bytes]`, only when Edgar asks for it |
| Which checks could go without a test noticing? | `CARGO="cargo gc" python3 tests/mutants.py [minutes] [path]`, only when Edgar asks for it. It runs broken compilers, so keep its memory cap |
| Is it faster? | `KERNELS="a b" bash tests/compare_perf.sh <ref-tinyc> [new] [rounds]`; copy the reference out of `target/` first |
| Did the output change at all? | `bash tests/run_identity.sh <ref> <new>`, which also names the kernels to time |
| Where do we stand? | `bash tests/run_perf.sh`; `PERF_NOVEC=1` turns the references' vectorizers off and shows the scalar gap |
| What would better forms or orders give? | `python3 tests/explore_forms.py <kernel>` |

The timers share `tests/cycles.py`, which picks a quiet core, repeats runs that something else
disturbed and marks what it could not get clean. The machine runs other services, so trust a
row without `disturbed`, and re-time one with it.

A new pass gets a `BLITZ_PASSES` name, a line in `docs/LAYOUT.md`, a lit test, and random
programs of the shape it consumes: a gap in the generators hid 682 failures of 1000 once. Plant
a bug in the pass and check that the generator catches it. Save any failing program under
`tests/fuzz/corpus/` before chasing it.

Before a release, and after a large change to the allocator, ask Edgar for a hunt. The gates use
the same seeds every run, and 0.2.1 shipped a crash they could not see.
