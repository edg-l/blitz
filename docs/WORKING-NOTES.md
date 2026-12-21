# Working notes

Forward-looking only: current state, what is next, and how to work. Rewrite
sections in place; history is git and `docs/MEASURED.md`. Where code lives:
`docs/LAYOUT.md`.

## Current state

- Cycles: `x1.72` against `gcc -O2`, `x2.20` against `clang -O2`, geomean over the
  24 `live` kernels (`bash tests/run_perf.sh`, Zen 3 Ryzen 5 5600). Worst:
  `byte_copy` `x6.43`, `matmul_rt` `x3.70`, `state_machine` `x3.53`.
  With the references' vectorizers off (`PERF_NOVEC=1`) it is `x1.51` and
  `x1.85`: that is the scalar gap, and the difference is what vectorization
  is worth against each. Read both before attributing a change to either.
- Every gate green: 1065 Rust tests, 701 lit, 410 differential (no skips, gcc
  and clang oracles), 26 corpus programs, fuzz `abi` 152, `mixed`/`args`/
  `pressure` 400 each, both `BLITZ_VERIFY` modes, codesize baselines current.
- No `P0` item is in the queue; `P0` in the ROADMAP still holds the items no
  reproducer names.
- **Single-kernel cycle swings of 10-50% on this machine are layout until
  shown otherwise.** Loop placement removes the op-cache share of them where a
  shift can; read `stalled-cycles-frontend` and
  `ic_oc_mode_switch.oc_ic_mode_switch` beside cycles for the rest.
- The e-graph is the instruction selector plus a cleanup rewriter, rewritten
  once per node at creation (`docs/EGRAPH.md`). Iterating to a fixpoint was
  worth 0.39% and is gone.
- **Compile time is superlinear in blocks x classes**: `secs ~ (B*C)^0.86`,
  R2=0.92, both levels on one line at different `B*C`. The remaining
  Theta(B*C) site is the splitter's pressure scan. `bash tests/profile.sh
  <src> [flags]` is the way in; `perf report` hangs on these profiles,
  `perf script` does not.

## Next

The queue, top to bottom, biggest measured gap first. Each entry names its tier
from Priorities in `docs/ROADMAP.md`. Iterate on the kernels a change touches:
`run_identity.sh` names them, then
`KERNELS="a b" bash tests/compare_perf.sh <ref> <new> 3` times only those, in
seconds; the full 24 is for the commit.

1. **Register copies in loops** -- `P1`, now the largest overhead the census
  sees. Of the 1049 instructions in the innermost loops of the 24 `live`
  kernels, **191 (18%) are register-to-register `mov`s** (176 of them 32-bit:
  copies, and zero extensions of an index), spread over every kernel; loads
  and stores at `[rsp+disp]` are down to 46 (4%). Census:
  `python3 tests/loop_census.py target/checked/tinyc tests/lit/live/*.c`.
  Next: sort the 191 by origin -- a phi copy on a back edge, a two-address
  op's `mov dst, src_a`, an index zero extension, a byte-register move -- and
  fix the largest source.

  **Spill traffic**, what is left of it. Block-parameter slot routing now weights a parameter's reads by loop depth
  and counts what it already routed (`split::detect_blockparam_slot_routing`;
  `BLITZ_DEBUG=split` names the rule behind each route). `transpose` is +2.4%
  against the build before parameter removal under `compare_perf.sh` while
  running 12% fewer instructions, with equal cycles under `perf stat` and
  instruction-fetch stalls up 30%: placement, not the loop's code.

  **Reload reuse in the `-O1` spill pass.** Its numbers below predate the
  parameter removal, which took most of the traffic they count; re-measure
  before acting on them.
  `spill::insert_spills` is spill-everywhere by construction: a reload before
  each use, each with a VReg of its own, deduplicated only across the operands
  of one instruction. Scanned off the emitted code -- same slot, same block, no
  store and no branch between -- that is **118 reloads across the 24 `live`
  kernels, in 17 of 24**, led by `sort_search` and `accum_pair` at 17 each. An
  upper bound: the scan does not track clobbers, so some sites are real. The
  two kernels with the heaviest traffic relative to their size are
  `sort_search`, **59% of whose 377 instructions are spill or reload** at
  `x4.12`, and `early_exit` at 42% and `x4.19` -- the two worst kernels whose
  gap vectorization does not explain.

2. **If-conversion's speculation budget** -- `P1`, written and parked in
  `git stash` ("ifconv speculation budget"). An arm may make up to one cheap
  pure operation unconditional, and what both arms pass costs nothing. Measured
  at budget 1 against master: **`hash_mix` -61%** (6.9M branch misses to 0.13M,
  its `if (h & 1) odd++` is a coin flip), but **`byte_copy` +40%** and
  `histogram` +4.5%. Both losses are one shape: the selected value feeds a loop's
  exit test (`byte_copy`'s `i = 256` on a difference) or a load address
  (`histogram`'s bucket), so a branch the predictor ran ahead of becomes a
  data dependence on two loads. Next: refuse a conversion whose selected value
  reaches the join loop's exit condition or a memory address, re-measure, ship.
  The `setcc` form for constant selects lost for the related reason that
  extraction sums costs instead of seeing the critical path (`docs/MEASURED.md`).

3. **Loop strength reduction** -- `P2`. Recomputed address arithmetic is now
  45 of the 1207 innermost-loop instructions (26 `movsxd`, 16 multiplies by a
  constant, 3 frame `lea`s), and the pass fires in `struct_fields` alone; the
  frame-index fold and SCCP's loop-nest constants took the rest. What remains
  is index widening (a 32-bit index promoted to a 64-bit induction variable
  kills the `movsxd` and the zero-extending copies) and the exit-test rewrite
  below. The history of the entry follows. In
  `state_machine`'s init loop gcc runs 5 instructions an iteration to blitz's
  10: an `imul` recomputing `i * 41` where gcc adds 41, and an index re-extended
  per access where gcc walks a pointer. Over the innermost loop bodies of the 24 `live` kernels, **204 of 1784 instructions
  (11%) are recomputed address arithmetic**: 72 frame-address `lea [rsp+disp]`,
  96 index sign-extensions, 36 invariant multiplies. It concentrates on the
  kernels the cycle ranking cannot otherwise explain -- `state_machine` 32%
  (`x3.48`), `matmul_rt` 25% (`x3.70`), `nested_carried` 20%, `transpose` 17%.
  `matmul_rt`'s `k` loop is the worked example: 19 instructions of which `i*n`,
  `&a` and `&b` are invariant and two `movslq` and one `imul` are
  strength-reducible, against `gcc`'s 7 with pointer induction variables.
  **It is not a perfect predictor and the exceptions matter**: `histogram` is
  21% at `x1.47`, and `sort_search` is 4% at `x4.12` because its problem is
  spill traffic instead. **Do not reach for a hoist to collect this** -- three
  routes that move the computation have been measured and all three lose.
  **The pass is written** (`compile::lsr`, `BLITZ_PASSES=+lsr`) and it loses
  too; what is left to do is the two things below it that make its argument
  true, in this order:
  - **Linear function test replacement.** The pointer replaces nothing while
    the loop's bound is still tested against the index, so both are carried and
    the register the claim above says is free is not. Compare the pointer
    against a limit computed in the preheader and the index dies.
  - **A register for the pointer's update.** `p + 4` emits `lea` and a copy
    where `add r, 4` would do. **Do not fix this in the cost model** -- that was
    tried and reverted at `+3.68%` cycles; see `docs/MEASURED.md`. The update and
    the parameter it feeds are the same storage, so the fix is that they share a
    register, which is coalescing's question and not extraction's.

4. **Vectorization, starting at the memcpy shapes** -- **previously
  absent**, worth about `-13%` of the geomean, the largest single item in this
  document. **`Type::V128` exists and a load or store of one lowers to
  `movdqu`, and one spills and reloads whole**; nothing produces one yet, and
  the two pieces below are what stand between that and a kernel getting faster.
  - **A `V128` block parameter is refused, not lowered.** A phi copy between two
    registers has no 128-bit move on its list -- the widths there are `OpSize`,
    which stops at 64 bits -- and a cycle among the copies breaks through the GPR
    scratch, which holds half a vector. All sixteen XMM registers are
    allocatable, so there is no scratch to park one in either. A vectorized
    reduction carries its accumulator across the back edge, so this is due before
    the reductions, not before the copy. `terminator.rs` returns a compile error
    naming it.
  - **The byte copy and the byte fill are recognized** (`compile::idiom`,
    `BLITZ_PASSES=-idiom`), worth `-9.8%` cycles on `byte_copy` measured
    min-of-N interleaved, which is `x13.5 -> x12.2`. Static instruction count
    goes **up** 15.6% there and that is the shape of the transform rather than a
    cost: the vector loop is spliced in front of the scalar one, which stays as
    the tail. What is **not** recognized: the backward copy (step `-1`, a third
    of `byte_copy`'s loops), and the reductions and the compare loop, which need
    real SIMD and a `V128` block parameter for the accumulator. `byte_copy` is
    `x12.2` and `gcc` emits 171 packed instructions in
  its `main`; `struct_fields` is 57% packed and `mixed_width` 36%. **Do not open
  with a general loop vectorizer.** The shapes that carry most of it are a
  unit-stride byte copy, a fill, and a unit-stride reduction -- memcpy/memset
  idiom recognition plus one reduction form, against a general dependence
  analysis. Needs a vector type in the IR and SSE2 isel, and **SSE2 is
  architectural on x86-64**, so this is the single-target thesis rather than an
  exception to it. It unblocks nothing else, which is why it is second.

5. **Pressure- and latency-aware extraction** -- the novel part of the acyclic
  e-graph. Rules fire once per node as the graph is rebuilt (`egraph::build`);
  exact use counts were tried and lose (`docs/MEASURED.md`). In order: an
  exact-extraction oracle (LP via glpk/cbc if installed, else brute force on
  small functions) to bound greedy's gap; a pressure term; a cost that tells
  latency on a dependence chain from work beside it, which is what the `setcc`
  experiment needed; then retest the reassociation rules that lost `+1.45%`.
  CFG passes recording aliases instead of merging stays deferred.

6. **What is left of the copies** -- `P1`, much smaller than it was, and **the
  two-address share of it is now measured and is not worth having**. blitz emits
  385 register-to-register moves in 2138 `bench` instructions against
  `gcc -O2`'s 429 in 2388, so the headline gap is closed; `BLITZ_DEBUG=stats`
  still puts 150 of 371 in `cp_other`, which is no longer one shape. What is
  left is `cp_edge` and `cp_other`, and both are the allocator's rather than
  instruction selection's -- see `docs/MEASURED.md` before pricing a copy
  at anything.

7. **Small, each measured or seen once:** a zeroing loop gcc turns into
  `rep stos` (`state_machine`'s `kept[i] = 0`); an `and 0xff` before a byte
  store, which the store's truncation makes redundant; a 32-bit value
  zero-extended by `mov` for an index when its producer already cleared the
  upper half; a 64-bit store of a small constant through a register
  (`tests/lit/asm/store_imm.c`); the splitter may still pick an ALU pair VReg as
  a victim (correct, possibly wasteful).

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
