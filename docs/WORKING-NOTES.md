# Working notes

Forward-looking only: current state, what is next, and how to work. Rewrite
sections in place; history is git and `docs/MEASURED.md`. Where code lives:
`docs/LAYOUT.md`.

## Current state

- Cycles: `x1.50` against `gcc -O2`, `x1.92` against `clang -O2`, geomean over the
  24 `live` kernels (`bash tests/run_perf.sh`, Zen 3 Ryzen 5 5600). Worst:
  `byte_copy` `x6.41`, `matmul_rt` `x3.72`, `state_machine` `x3.37`.
  `PERF_NOVEC=1` (the references' vectorizers off) gives the scalar gap:
  `x1.32` and `x1.61`, so vectorization is worth 13.7% against `gcc`. Worst
  scalar: `state_machine` `x3.01`, `byte_copy` `x2.81`, `transpose` `x2.24`,
  `struct_fields` `x2.07`, `matmul_rt` `x1.81`. Read both before attributing a
  change to either.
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

The queue, top to bottom, biggest measured gap first. Each entry names its tier
from Priorities in `docs/ROADMAP.md`. Iterate on the kernels a change touches:
`run_identity.sh` names them, then
`KERNELS="a b" bash tests/compare_perf.sh <ref> <new> 3` times only those, in
seconds; the full 24 is for the commit.

1. **Loop strength reduction** -- `P2`. Recomputed address arithmetic is now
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

2. **Vectorization, starting at the memcpy shapes** -- **previously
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

3. **Pressure- and latency-aware extraction** -- the novel part of the acyclic
  e-graph. Rules fire once per node as the graph is rebuilt (`egraph::build`);
  exact use counts were tried and lose (`docs/MEASURED.md`). In order: an
  exact-extraction oracle (LP via glpk/cbc if installed, else brute force on
  small functions) to bound greedy's gap; a pressure term; a cost that tells
  latency on a dependence chain from work beside it, which is what the `setcc`
  experiment needed; then retest the reassociation rules that lost `+1.45%`.
  CFG passes recording aliases instead of merging stays deferred.

4. **Small, each measured or seen once:** a zeroing loop gcc turns into
  `rep stos` (`state_machine`'s `kept[i] = 0`); an `and 0xff` before a byte
  store, which the store's truncation makes redundant; a 32-bit value
  zero-extended by `mov` for an index when its producer already cleared the
  upper half; a 64-bit store of a small constant through a register
  (`tests/lit/asm/store_imm.c`); the splitter may still pick an ALU pair VReg as
  a victim (correct, possibly wasteful); `transpose` is +2.4% against the
  build before parameter removal while running 12% fewer instructions, with
  instruction-fetch stalls up 30% under `perf stat`: placement, not its loop.
  Spill traffic is not on this list: 28 of the 1022 innermost-loop instructions
  over the 24 `live` kernels touch `[rsp+disp]`, and removing 18 of them moved
  no cycles (`docs/MEASURED.md`).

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
