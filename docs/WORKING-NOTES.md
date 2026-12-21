# Working notes

The one plan. Forward-looking only: current state, what is next, and how to work. Rewrite
sections in place; history is git and `docs/MEASURED.md`. Where code lives:
`docs/LAYOUT.md`.

## Current state

- Cycles: `x1.075` against `gcc -O2`, `x1.372` against `clang -O2`, geomean
  over the 24 `live` kernels (`bash tests/run_perf.sh`, Zen 3 Ryzen 5 5600).
  Worst: `sort_search` `x1.21` (`x1.13` to `x1.21` between runs), `struct_fields`
  `x1.17`, `byte_copy` `x1.16`, `call_inlinable`, `float_reduce` and `transpose`
  `x1.14`. `PERF_NOVEC=1` (the references' vectorizers off) gives the scalar gap:
  `x0.940` and `x1.149`. Read both before attributing a change to either. The
  largest scalar gaps are `call_in_pressure` (`x1.16`), `call_inlinable`
  (`x1.14`), `sort_search` and `tail_recursion` (`x1.13`). `tail_recursion` is
  `x3.51` against clang, unexplained.
- Every gate green: 1096 Rust tests, 751 lit, 433 differential (no skips, gcc
  and clang oracles), 33 corpus programs, fuzz `abi` 152, `mixed`/`args`/
  `pressure`/`state`/`index` 400 each, both `BLITZ_VERIFY` modes, codesize
  baselines current.
- **Single-kernel cycle swings of 10-50% on this machine are layout until
  shown otherwise.** Loop placement removes the op-cache share of them where a
  shift can; read `stalled-cycles-frontend` and
  `ic_oc_mode_switch.oc_ic_mode_switch` beside cycles for the rest.
- The e-graph is the instruction selector plus a cleanup rewriter, rewritten
  once per node at creation (`docs/EGRAPH.md`). Iterating to a fixpoint was
  worth 0.39% and is gone.
- **Compile time**: the 6048-line `~/.cache/blitz-perf/inputs/big.c` takes
  0.29s at `-O1` and 0.17s at `-O0`. The profile is flat now: SCCP, if-conversion,
  the rewrite and linearization at 7-10% each. The quadratic sites so far were
  all one shape, a whole-function structure rebuilt per loop or per candidate
  (a scan of the e-class arena, every block's predecessor list, every
  parameter re-evaluated each round), so look for that first. The remaining
  Theta(B*C) site is the splitter's pressure scan. `bash tests/profile.sh
  <src> [flags]` is the way in; it symbolizes with `--no-inline`, because the
  inlined frames perf otherwise reports credit the wrong pass.

## Next

In order. Iterate on the kernels a change touches: `run_identity.sh` names them,
then `KERNELS="a b" bash tests/compare_perf.sh <ref> <new> 3` times only those,
in seconds; the full 24 is for the commit. Finished items are deleted from this
file, not ticked.

1. **Constant conversions folded where the IR is built.** `long i; i + 1` holds
  its step as `sext(iconst 1)`, which `EGraph::get_constant` does not see before
  the rewrite, so no loop pass recognizes a 64-bit counter: strength reduction,
  the vectorizer and the non-negative index proof all skip the loop. The `live`
  kernels count in `int` and hide it.
  Then **value ranges**: a mask dropped because its operand cannot reach it
  (`((i & 255) * 3 + s) & 1023` with `s <= 63` in `call_inlinable`, about 3%),
  which needs an upper bound beside the known bits. It comes before the
  experiment below because the rules read such facts, so more forms become
  available to choose from.

2. **Measure what a better choice of form could be worth.** Take the hot loops of
  6 to 8 `live` kernels (`sort_search`, `call_inlinable`, `hash_mix`,
  `pointer_chase` among them), add a debug switch that forces a chosen e-graph
  form instead of the cheapest, and time the alternatives per loop. Report the
  best found against what extraction picks. Under 3% is noise until repeated with
  shifted code layout. When a form that should win loses, read the code for an
  ordinary flaw first: two copy bugs made the `cmov` conversion look 14.5% slower.
  A general flaw found here is fixed before going on.

3. **A cost model for x86-64, only if item 2 finds 3% geomean or more.**
  Extraction sums a price per node and cannot see the critical path, a copy a
  two-operand instruction forces, or register pressure. Add those one at a time,
  each measured; exact use counts were tried and lose (`docs/MEASURED.md`).
  Latency-aware scheduling shares the numbers and belongs here. Retest `setcc`,
  `movzx`, load folding and the reassociation rules that lost `+1.45%`. Success
  is choosing each only where it wins. Prior work: *Exact Pattern-Aware
  Extraction for Equality Saturation via Bounded-Depth Tree Covering*
  (Algorithms, May 2026) and arXiv 2602.16707. Under the cutoff, record it in
  `docs/MEASURED.md` and go on to item 4.

4. **clang's lead on `tail_recursion` (`x3.51`) and `early_exit` (`x2.30`)**:
  diagnose first. Loop unrolling is a suspect, unmeasured.

5. **Vectorizer: what is left.** Legality is one rule
  (`compile::dependence::window_conflict`), records are access groups, any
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
  emits a runtime overlap check. Not reachable yet: min/max reductions (a max
  loop if-converts into a `Select`, which `reduce::step_of` does not read as
  smax/smin).
  Baseline x86-64 throughout; v2/v3/v4 and `native` follow as target levels.

6. **Small, each measured or seen once:** the scheduler can put
  an `add` between a `sub` and the `cmov` reading its flags, and `flags_remat`
  then emits a `cmp` of the same operands (`t = a - b; if (a > b)` with an
  `a + b` arm); `compile::carry` proves its
  preheader load safe only inside a stack slot, so an array behind a pointer
  keeps reloading what it stored (guard the first load with the loop's own
  entry test instead); `byte_copy`'s
  init loop stores each zero byte from a register it clears first
  (`xor al,al; mov [..],al`) where `mov byte [..],0` needs none; a zeroing loop gcc turns into
  `rep stos` (`state_machine`'s `kept[i] = 0`); an `and 0xff` before a byte
  store, which the store's truncation makes redundant; a 32-bit value
  zero-extended by `mov` for an index when its producer already cleared the
  upper half; a 64-bit store of a small constant through a register
  (`tests/lit/asm/store_imm.c`); a byte or word updated in place, which
  `emit::mem_fold` leaves as three instructions because the flags differ; the
  splitter may still pick an ALU pair VReg as
  a victim (correct, possibly wasteful).
  Spill traffic is not on this list: 28 of the 1022 innermost-loop instructions
  over the 24 `live` kernels touch `[rsp+disp]`, and removing 18 of them moved
  no cycles (`docs/MEASURED.md`).

## Ideas, unmeasured

Not in order and not scheduled. The first step for any of them is to measure what
it is worth.

- Memory analysis across blocks (memory SSA): forwarding, DSE and dead-load
  elimination are intra-block. Count what they decline for want of it first. A
  call also clobbers every stack slot, including ones whose address never escapes.
- The loop index and its zero extension in one register: needs Chaitin's move rule
  (a copy's two ends do not interfere) and a proof that the index's upper half is
  zero. The `mov r32,r32` left there is eliminated at rename, so expect little.
- Narrowing by width, `(min_bits, signed)` per class: `(uint8_t)x + 1` need not
  promote to `i32`. Needs item 3's cost model.
- `nsw`/`nuw` op flags, a prerequisite for the signed rewrites the ROADMAP's
  decisions reject. Count how often their patterns occur first.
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
- Correctness: an audit for facts derived in two places; a reference IR
  interpreter; `gen_c.py` generating structs, which would also let the corpus price
  offset-aware alias analysis.
- Diagnostics, built when an absence next costs a session: `f0:v14` instead of a
  bare `v14` in dumps, a `BLITZ_DEBUG=spill` category (read the choice off the
  list the colouring ran on, not off the result).
- `static` functions kept in a separate compilation, because `ir::Function`
  carries no visibility.
- tinyc, only where it blocks an experiment: `switch` and jump tables, variadic
  definitions, SysV struct passing, `sizeof(expr)`.
- DWARF, wanted eventually; the ROADMAP's non-goals say what it constrains now.
- Tidying: two types named `VRegSet` (`regalloc::interference`,
  `regalloc::vregset`) and two alias chases (`coalesce::chase_alias`,
  `global_allocator::chase_u32`).

**Do not start in the register allocator, the splitter, or the block-parameter
machinery without reading `docs/REGALLOC.md` first.** It is the record of what
eleven steps measured, including the predictions that were wrong.

## How to work

- Build and test commands, the gates and the lit-test conventions are in
  `CLAUDE.md` (local) and `README.md`. Every harness runs the `checked` profile.
- **Every gate in one command**: `CARGO="cargo gc" bash tests/gates.sh [--full]`
  before each commit; `--full` adds the fuzz sweep.
- **Is it faster**: `bash tests/compare_perf.sh <ref-tinyc> [new] [rounds]`,
  copying the reference binary out of `target/` first. Cycles rank; static
  instruction counts (`run_codesize.sh`) are a diagnostic and invert on
  latency trades. ~1% per kernel is noise.
- **Did output change at all**: `bash tests/run_identity.sh <ref> <new>`, the
  check for a refactor.
- One change per measurement. A change that moves code a few bytes can swing a
  kernel by a double-digit percentage on its own.
- A wrong answer or a compile failure: `docs/DEBUGGING.md` first, and save the
  program under `tests/fuzz/corpus/` before chasing it.
- Record wins and losses in `docs/MEASURED.md` with the numbers and the
  mechanism, and interesting results in `blog-ideas.md` (local).
