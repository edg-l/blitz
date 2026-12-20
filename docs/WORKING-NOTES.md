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
- Every gate green: 1041 Rust tests, 604 lit, 362 differential (no skips, gcc
  and clang oracles), 25 corpus programs, fuzz `abi` 152, `mixed`/`args`/
  `pressure` 400 each, both `BLITZ_VERIFY` modes, codesize baselines current.
- No `P0` item is in the queue; `P0` in the ROADMAP still holds the items no
  reproducer names.
- **Single-kernel cycle swings of 10-50% on this machine are layout until
  shown otherwise.** Read `stalled-cycles-frontend` and
  `ic_oc_mode_switch.oc_ic_mode_switch` beside cycles; the first `Next` entry
  is what removes this.
- The e-graph is the instruction selector plus a cleanup rewriter, rewritten
  once per node at creation (`docs/EGRAPH.md`). Iterating to a fixpoint was
  worth 0.39% and is gone.
- **Compile time is superlinear in blocks x classes**: `secs ~ (B*C)^0.86`,
  R2=0.92, both levels on one line at different `B*C`. The remaining
  Theta(B*C) site is the splitter's pressure scan. `bash tests/profile.sh
  <src> [flags]` is the way in; `perf report` hangs on these profiles,
  `perf script` does not.

## Next

The queue, top to bottom. Each entry names its tier from Priorities in
`docs/ROADMAP.md` rather than restating it. **Counts in the later entries were
taken before the back-end fixes of 2026-12-19** (forwarding parameters, constant
remat, folded addresses), which cut `-O1` spills by about half: re-count before
acting on one.

- **Loop placement against Zen 3's op cache (P2).** Header alignment is to 16
  bytes. Deleting one dead `lea` from `branchy_filter` cost `+33%` cycles with
  5.5% fewer instructions and unchanged branch misses: front-end stall cycles
  went 24M -> 84M and op-cache-to-I-cache mode switches 4M -> 15M
  (`perf stat -e stalled-cycles-frontend,ic_oc_mode_switch.oc_ic_mode_switch`).
  `struct_fields` moved `+10%` on a same-count change with no front-end
  difference, so not every swing is this one. 32- and 64-byte header alignment
  both lose (`docs/MEASURED.md`): packing `branchy_filter`'s loop into one
  64-byte line multiplies mode switches 8x. **Measured over the 24 kernels at
  16/32/64 alignment (72 binaries): every hot 64-byte line holding 8 branches
  switches at 0.8-41 per kcycle; every one holding 7 or fewer is at <=0.41.**
  AMD's Family 19h guide (56665, 2.9.1) gives 64 sets x 8 ways of 8-op entries
  and OC re-entry only at a branch target, but no per-line entry limit; a line
  mapping to one set, with each branch target starting an entry, would explain
  8 branches overflowing it -- inference, not documented. 2.8.3 recommends
  aligning a hot loop's *end* to a line's last byte. Next: a layout guard that
  keeps any loop line under 8 branches.

- **Vectorization, starting at the memcpy shapes** -- **previously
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

- **Pressure-aware extraction** (`aegraph.plan.md`, local), the novel part of
  the acyclic e-graph. Rules fire once per node as the graph is rebuilt
  (`egraph::build`); exact use counts were tried and lose (`docs/MEASURED.md`).
  Next: an exact-extraction oracle to bound greedy's gap, then a pressure term
  in extraction, then retest the reassociation rules that lost `+1.45%` to
  pressure. CFG passes recording aliases instead of merging is deferred.
- **Loop strength reduction** -- `P1`, and **it now has its measurement**. Over
  the innermost loop bodies of the 24 `live` kernels, **204 of 1784 instructions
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
- **Reload reuse in the `-O1` spill pass** -- `P1`, and it has a number.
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
- **What is left of the copies** -- `P1`, much smaller than it was, and **the
  two-address share of it is now measured and is not worth having**. blitz emits
  385 register-to-register moves in 2138 `bench` instructions against
  `gcc -O2`'s 429 in 2388, so the headline gap is closed; `BLITZ_DEBUG=stats`
  still puts 150 of 371 in `cp_other`, which is no longer one shape. What is
  left is `cp_edge` and `cp_other`, and both are the allocator's rather than
  instruction selection's -- see `docs/MEASURED.md` before pricing a copy
  at anything.

Below the first, **no open entry has a measurement**, which is the state to
read this document in. `P1` is ordered by argument, and **`P2` is where the
single-target thesis pays off**, though half of it is unreachable until tinyc
grows builtins -- see the note there.

The argument this paragraph used to make is gone and worth not repeating: it
said the temptation is to start on GVN or LSR because they are the recognizable
names, and that neither is where blitz is losing, because the whole instruction
gap to gcc was copies. **The copies are closed** -- blitz emits 385 in 2138
`bench` instructions against `gcc -O2`'s 429 in 2388 -- and **the GVN item was
closed by discovering it did not exist**, since the e-graph is function-wide.
So there is no longer a measured gap pointing anywhere in particular, which is
exactly why the open `P1` entries need counting before they need code.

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
