# Working notes

Forward-looking only: current state, what is next, and how to work. Rewrite
sections in place; history is git and `docs/MEASURED.md`. Where code lives:
`docs/LAYOUT.md`.

## Current state

- Cycles: `x1.277` against `gcc -O2`, `x1.636` against `clang -O2`, geomean
  over the 24 `live` kernels (`bash tests/run_perf.sh`, Zen 3 Ryzen 5 5600).
  Worst: `matmul_rt` `x2.45`, `struct_fields` `x2.46`, `state_machine` `x1.75`,
  `nested_carried` `x1.66`, `branchy_filter` `x1.56`; `transpose` is `x1.44`,
  `byte_copy` `x1.08` and `x0.63` against clang. `PERF_NOVEC=1` (the
  references' vectorizers off) gives the scalar gap: `x1.088` and `x1.327`.
  Read both before attributing a change to either.
- Every gate green: 1075 Rust tests, 714 lit, 416 differential (no skips, gcc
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

1. **Vectorization: the remaining shapes** -- init loops and sums are done
  (`compile::vectorize`; `-8.31%` and then `-3.32%` geomean,
  `docs/MEASURED.md`). Left: **a product by a non-constant**
  (`transpose`'s `b[i] * ((i & 3) + 1)`: SSE2 has no 32-bit lane multiply, so
  `pmuludq` on even and odd lanes and a shuffle), a **sign-extended sum**
  (`(int)halves[i]`), and `struct_fields`' strided fields. `byte_copy`'s
  remaining time is its `first_diff` search, an early-exit loop that `gcc`
  does not vectorize either. Out of scope: `matmul_rt`'s inner product, which
  `gcc` vectorizes across `j`. Baseline x86-64 throughout; v2/v3/v4 and
  `native` follow as target levels, with lane ops already defined against a
  width so a wider level is a lowering.
  - **Not a general loop vectorizer**: no dependence analysis beyond what the
    shapes need. SSE2 is architectural on x86-64, so this is the single-target
    thesis rather than an exception to it.
  - **Re-measure after every vector change with the whole 24**: the regressions
    the first version showed were all loop placement, not vector code.

2. **Linear function test replacement** -- `P2`. Loop strength reduction is
  on (`compile::lsr`, `docs/MEASURED.md`), and a loop whose index now serves
  only its exit test still carries it: `transpose`'s transpose loop is 9
  instructions, two of them `inc ecx; cmp ecx, 0x20` beside two stepped
  pointers. Compare one pointer against a limit computed in the preheader and
  the index dies, one register and one instruction an iteration. The limit is
  `rebuild_at_entry` of the address at the bound's value, so it is the same
  machinery the pass already has; the condition is that the index has no
  other use in the loop and the step divides the distance. Then look at
  `struct_fields`, where the pointers LSR adds took its innermost loop from 4
  spill instructions to 6 (it still measured 3% faster).
  **Do not fix the pointer's update in the cost model** -- that was tried and
  reverted at `+3.68%` cycles (`docs/MEASURED.md`); it is fixed in the
  allocator, where a `lea` may reuse a dying operand's register.

3. **Pressure- and latency-aware extraction** -- the novel part of the acyclic
  e-graph. Rules fire once per node as the graph is rebuilt (`egraph::build`);
  exact use counts were tried and lose (`docs/MEASURED.md`). In order: an
  exact-extraction oracle (LP via glpk/cbc if installed, else brute force on
  small functions) to bound greedy's gap; a pressure term; a cost that tells
  latency on a dependence chain from work beside it, which is what the `setcc`
  experiment needed; then retest the reassociation rules that lost `+1.45%`.
  CFG passes recording aliases instead of merging stays deferred.

4. **Small, each measured or seen once:** `struct_fields`' record-update
  loop spills and reloads through `[rsp]` though it holds a handful of values,
  about a fifth of that kernel's samples under `perf annotate`; `byte_copy`'s
  init loop stores each zero byte from a register it clears first
  (`xor al,al; mov [..],al`) where `mov byte [..],0` needs none; a zeroing loop gcc turns into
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
