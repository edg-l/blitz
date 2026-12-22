# Roadmap and working notes

The one plan: where blitz stands, what is next in order, and how to work. Forward-looking
only. Finished work is deleted from here; what it measured is in `docs/MEASURED.md`,
and what is settled is in `docs/DECISIONS.md`.

**Picking this up**: read this file, take the first open item, and do its "first" line.
Nothing else is needed to start, except `docs/REGALLOC.md` before touching the
allocator, the splitter or block parameters, and `docs/DEBUGGING.md` when an answer is
wrong.

## Where it stands

- **`x0.989` against `gcc -O2`, `x1.263` against `clang -O2`**: cycles, geomean over
  the 24 `live` kernels (`bash tests/run_perf.sh`, Zen 3 Ryzen 5 5600).
  Worst against gcc: `sort_search` (`x1.22`), `struct_fields` (`x1.16`),
  `float_reduce` (`x1.14`), `byte_copy` (`x1.13`), `branchy_filter` (`x1.11`).
  Worst against clang: `branchy_filter` (`x3.20`), `array_stride` (`x3.12`),
  `tail_recursion` (`x2.76`), `bitscan` (`x2.34`).
- **Level with gcc on these kernels is not level with gcc.** They are small, they are
  ours, and most mask their totals to stay clear of overflow, which blitz optimizes
  and gcc does not. That alone is worth 5.9% here.
- **The e-graph earns its place as the instruction selector**, not yet as a source of
  speed gcc cannot reach. Better choices of form and order were searched exhaustively
  and are worth 2.0% to 2.2%, under the 3% set for building on it.
- Every gate is green (`tests/gates.sh --full`); codesize baselines are current.
- **Compile time**: the 6048-line `~/.cache/blitz-perf/inputs/big.c` takes
  0.27s at `-O1` and 0.18s at `-O0`. The profile is flat: SCCP, the rewrite,
  linearization and allocation at about 10% each, no function above about 3% itself.
  The quadratic sites so far were all one shape, a whole-function structure rebuilt per loop or per candidate
  (a scan of the e-class arena, every block's predecessor list, every
  parameter re-evaluated each round), so look for that first. The remaining
  Theta(B*C) site is the splitter's pressure scan. `bash tests/profile.sh
  <src> [flags]` is the way in; it symbolizes with `--no-inline`, because the
  inlined frames perf otherwise reports credit the wrong pass.

## Roadmap

A known bug comes before any item here. In order. Two threads run through it: close the gaps where the cause is known, and find
where one target and one e-graph can do what gcc and clang do not.

1. **Loops whose body branches, vectorized.** This is clang's `x3.2` on `branchy_filter`: it
  compares four values at once and picks each lane's result with the mask. Held to one
  vector and no unrolling, clang runs 40M instructions where blitz runs 102M.
  `ifconv` does not help, because it refuses an arm that computes (`pos + v`), and for the
  scalar loop that is right. So flatten the branches in the vector loop alone; the scalar
  loop stays as it is and runs the tail.
  *First*: for a body that is nested diamonds and triangles with no effect in an arm, give
  each join parameter the value `Select(cond, a, b)` and hand `reductions_of` those
  back-edge values instead of `header_arg`'s.
  *Then*: (a) `reduce::step_of` reads `Select(c, p + a, p + b)` as `p + Select(c, a, b)`;
  (b) `VecOp` gets a signed greater-than and an equality (`pcmpgt`, `pcmpeq`), with
  encodings, `interp` and `irfuzz` cases; (c) the translator says a `Select` as
  `b ^ ((a ^ b) & mask)`, where the compared values are as wide as a lane. SSE2 has no
  64-bit compare, and an unsigned one flips the top bit first.
  Needs a generator shape with conditional totals.

2. **A short outer loop unrolled completely.** This is clang's `x3.1` on `array_stride`:
  `for (stride = 1; stride < 5; ..)` becomes four loops, each with a stride known at compile
  time that the vectorizer can take. Unrolling it by hand takes blitz from 101M to 66M
  instructions. Time it on a quiet machine: the runs so far were disturbed.
  *First*: copy the body once per iteration where the trip count is a small constant and the
  loop holds another loop. `specialize` already copies a loop's body per state.

3. **A price that sees the critical path.** The one form the search found that is
  explained and large: `x * 7` as `mov; shl; sub` (2 cycles) for `imul` (3) is worth 9% on
  `call_in_pressure`, because the multiply is on the loop's longest chain. A price per
  node cannot tell that chain from any other.
  *First*: mark the classes on a loop's recurrence before extraction and charge latency
  only there. Retest `movzx`, `setcc` and folded loads, which lost under the flat price.
  *Stop if* it does not take each form only where it wins.

4. **Programs that are not ours.** Every number above is from 24 kernels written for this
  project. *First*: pick 5 to 10 small public C programs tinyc can compile, or nearly, and
  add them to the ranking as a separate corpus.

5. **Vectorizer: what is left.** Legality is one rule
  (`compile::dependence::window_conflict`), pointers that may overlap are compared on entry
  (`overlap_checks`) when both move at one speed, records are access groups, any
  add/and/or/xor reduction chain is recognized and 32-bit lanes multiply.
  Still refused, by measured count over the 24 `live` kernels: bodies that
  branch or have blocks off the chain (most loops), a stride no interleave
  covers (`transpose`'s column walk, 128 bytes, which `gcc -O2` and `clang -O2`
  leave scalar too), an access running against the counter (`a[n - i]`, which
  needs its lanes reversed with `pshufd`), a value that is not
  lane-wise (division, a gather), recurrences that are not reductions.
  Outer loops holding one inner loop are done too (`vectorize/outer.rs`),
  with the inner loop storing nothing and every load proved apart from every
  store; a pointer-parameter nest is refused on aliasing alone, where gcc
  emits a runtime overlap check. `overlap_checks` does not carry over as it is: the inner
  loop's loads sweep a range, so the check has to compare ranges. Not reachable yet: min/max reductions (a max
  loop if-converts into a `Select`, which `reduce::step_of` does not read as
  smax/smin).
  Baseline x86-64 throughout; v2/v3/v4 and `native` follow as target levels.
  A counter can be signed, unsigned or run until it meets its limit, and can end at a value
  known only at run time. Refused: a runtime limit counted down to, and an outer loop with
  a runtime bound.
  *First*: a nest whose outer bound is a runtime value, through `Counter::vector_bound` as
  flat loops have it, and time a matrix product with a size argument.

### Small, each measured or seen once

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
