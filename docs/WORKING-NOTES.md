# Working notes

Forward-looking only: current state, what is next, and how to work. Rewrite
sections in place; history is git and `docs/MEASURED.md`. Where code lives:
`docs/LAYOUT.md`.

## Current state

- Cycles: `x1.104` against `gcc -O2`, `x1.412` against `clang -O2`, geomean
  over the 24 `live` kernels (`bash tests/run_perf.sh`, Zen 3 Ryzen 5 5600).
  Worst: `call_hot` `x1.39`, `transpose` `x1.32`, `tail_recursion` `x1.23`,
  `branchy_filter` `x1.21`, `byte_copy` `x1.20`. `PERF_NOVEC=1` (the
  references' vectorizers off) gives the scalar gap: `x0.970` and `x1.182`.
  Read both before attributing a change to either. Where gcc's vectorizer is
  still worth most: `byte_copy` (`x0.53` without it), `transpose` (`x1.02`),
  `struct_fields` (`x0.96`); the largest scalar gaps are `call_hot` (`x1.40`),
  `tail_recursion` (`x1.22`) and `branchy_filter` (`x1.19`).
- Every gate green: 1083 Rust tests, 737 lit, 427 differential (no skips, gcc
  and clang oracles), 30 corpus programs, fuzz `abi` 152, `mixed`/`args`/
  `pressure`/`state` 400 each, both `BLITZ_VERIFY` modes, codesize baselines
  current.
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

1. **`call_hot`: duplicate the return tail** -- `P1`. `mix`'s out-of-line arm
  jumps back to a short `and; ret`; copying that tail into the arm removes the
  jump. Unmeasured. Raising `ifconv::SPECULATION_BUDGET` to 2 instead is
  ruled out (`docs/MEASURED.md`).

2. **Vectorizer: what is left** -- `P1`. Legality is one rule
  (`compile::dependence::window_conflict`), records are access groups, any
  add/and/or/xor reduction chain is recognized and 32-bit lanes multiply.
  Still refused, by measured count over the 24 `live` kernels: bodies that
  branch or have blocks off the chain (most loops), a stride no interleave
  covers (`transpose`'s column walk, 128 bytes), a value that is not
  lane-wise (division, a gather), recurrences that are not reductions.
  Outer loops holding one inner loop are done too (`vectorize/outer.rs`),
  with the inner loop storing nothing and every load proved apart from every
  store; a pointer-parameter nest is refused on aliasing alone, where gcc
  emits a runtime overlap check. Not reachable yet: min/max reductions (a max
  loop if-converts into a `Select`, which `reduce::step_of` does not read as
  smax/smin).
  Baseline x86-64 throughout; v2/v3/v4 and `native` follow as target levels.

3. **Pressure- and latency-aware extraction** -- the novel part of the acyclic
  e-graph. Rules fire once per node as the graph is rebuilt (`egraph::build`);
  exact use counts were tried and lose (`docs/MEASURED.md`). In order: an
  exact-extraction oracle (LP via glpk/cbc if installed, else brute force on
  small functions) to bound greedy's gap; a pressure term; a cost that tells
  latency on a dependence chain from work beside it, which is what the `setcc`
  experiment needed; then retest the reassociation rules that lost `+1.45%`.
  CFG passes recording aliases instead of merging stays deferred.

4. **Small, each measured or seen once:** `compile::carry` proves its
  preheader load safe only inside a stack slot, so an array behind a pointer
  keeps reloading what it stored (guard the first load with the loop's own
  entry test instead); `byte_copy`'s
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
