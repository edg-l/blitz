# Blitz Roadmap

## Goal

Produce the best possible x86-64 machine code. Blitz targets **one** ISA on
purpose: the optimizer can reason natively about addressing modes, flags, LEA,
multi-output instructions, and uarch behavior instead of laundering everything
through a target-neutral IR. Anything a portable backend has to generalize away
is fair game here.

The measure of success is how fast the emitted code runs against `gcc -O2` /
`clang -O2` on the same input, in CPU cycles.

**Where that stands: `x1.075` against `gcc -O2` and `x1.372` against `clang -O2`**,
geometric mean of the per-program cycle ratio over the 24 `live` kernels, from
`bash tests/run_perf.sh` (gcc 14.2, on a Zen 3 Ryzen 5 5600). Worst is
`sort_search` at `x1.21`, then `struct_fields` at `x1.17` and `byte_copy` at
`x1.16`.

Read `live`, not `bench`. Both exist, but `bench`'s kernels resist folding only
by being large enough that `gcc` gives up. Every `live` kernel seeds its data
from `argc`, which no reference compiler can evaluate, and takes its repeat
count from `argc` too, so the harness scales the work by passing arguments.

**Instruction counts are diagnostics, not the ranking, and this was measured
rather than assumed.** `run_codesize.sh --gap` reads `x1.29` on the same corpus,
which is 2.4x better than the truth. Two independent reasons, and both matter:

- **A static count is unweighted by execution frequency.** A loop body run a
  million times counts once, so a corpus of loop kernels -- which is what `live`
  is -- reports mostly the quality of its own straight-line setup code.
- **Instruction counts invert on latency-for-instruction trades**, which are
  trades worth making. `x * 7` as `shl; sub` retires one *more* instruction than
  `imul` and costs `1.1%` fewer cycles; gcc makes that trade routinely. A metric
  that scores it as a regression cannot rank a compiler against gcc.

The second is why the `clang` column used to need a disclaimer: static counting
had blitz *ahead* of `clang` at `x0.78`, because `clang` unrolls and vectorizes
into more instructions that run faster. It is 2.7x faster, and the number now
says so instead of needing a paragraph explaining when it means the opposite.

**Wall clock is not the instrument.** It reads 0.9-45% run to run here against
cycles' ~1%, because it measures the machine's scheduler as much as the code.

**IPC is not a goal either.** `run_perf.sh` prints it because it says *why* a
kernel is slow -- high IPC with high cycles is too much work, low IPC with high
cycles is stalls -- not because more is better. A compiler emitting more, cheaper
instructions raises IPC while doing more work.

Correctness is a precondition, not a tradeoff against that. An aggressive
single-target optimizer has more room to be subtly wrong than a conservative
portable one, so the correctness infrastructure is part of the goal rather than
overhead against it.

## Non-goals

- **tinyc is not a product.** It exists to feed the backend real-ish input and
  to make tests readable. Frontend work happens only when a missing C feature
  blocks a codegen experiment we want to run. Never for its own sake.
  Explicitly not planned: preprocessor, typedef/enum/union, initializer lists,
  function pointers, bitfields, diagnostics quality.
- **Multi-target.** Single-ISA specialization is the whole thesis.
- **Toolchain completeness** for now: `.eh_frame`/CFI, PIC/PIE, TLS, inline asm,
  atomics, sanitizers, LTO, PGO. These are what a *shipping* compiler needs, not
  what a *good* optimizer needs.

**DWARF is wanted eventually**, which is the one item that has moved off this
list. It is not scheduled, but it constrains decisions now: `-O0` has to stay
the level that maps to source, so a pass that deletes a value someone could
inspect does not belong there. That is the line the DCE split is drawn on, and
it is the line a fast `-O0` allocator sits on the right side of -- locals in
frame slots at fixed offsets is what debug info describes.

## Register allocation is the binding constraint

**Five measurements say so.** Each of these is a transform
that provably removes work from a loop body, and each was reverted because of
what the allocator charged for the live range it created -- never because the
transform was wrong:

| what was tried | what it cost |
| --- | --- |
| LICM hoisting every invariant it can prove | net loss |
| LICM's pressure budget, arithmetic corrected | `+5.0%` cycles |
| `class_placement` unrestricted | `+6.5%` spills, `+10.1%` reloads, `+13.8%` cycles |
| `class_placement` exempting the remat-free classes | `+9.4%` cycles |
| inlining refusing where the loop already overflows | 15 of 18 `fuzz` rows worse, to `+30.7%` |

The optimizer gaps are real and the price of collecting them is set here.
The literature frames it the same way -- register allocation and instruction scheduling are standardly described as
contradicting optimizations, and blitz runs a pressure-blind DAG scheduler into a
Chaitin-Briggs colourer whose spill pass is spill-everywhere.

**The order is *not* backwards, and an earlier draft of this section said it
was.** `split.rs` is already the spill-before-colour pass Braun-Hack (CC 2009,
*Register Spilling and Live-Range Splitting for SSA-Form Programs*) describes:
pressure-driven, run ahead of allocation, and gated on a real colouring probe
(`spill_rounds` of 0). `allocate_global`'s colour-then-spill loop is the
*fallback* for what the splitter could not relieve, not the primary path. So the
Braun-Hack import that looked available here is the eviction **rule**, not the
ordering -- and the Belady entry in `docs/MEASURED.md` is what happened when
that rule was tried.

## Where the rest lives

- The plan: what is next, in order, and the ideas not yet measured, in
  `docs/WORKING-NOTES.md`. No open work is listed here.
- Everything tried and closed, with what it measured: `docs/MEASURED.md`. Read
  it before reopening anything.
- The register allocator's own record, eleven steps with the predictions that
  were wrong: `docs/REGALLOC.md`. Read it before starting in the allocator, the
  splitter or the block-parameter machinery.
- How to find a miscompile: `docs/DEBUGGING.md`.

## Correctness comes first

A fast wrong answer is worthless, and an optimizer this size certainly has
subtle bugs left. Miscompiles here are found by generated programs and their
oracles, not by a hand-written test happening to hit the right shape, so the
generators have to stay ahead of the compiler. The priors on where bugs live:
**regalloc** (splitting, coalescing, spill/remat, cross-block liveness) first by
a wide margin, then the **memory passes**, then **isel width and type handling**.

**A second implementation of a pass is the best bug finder in the project.**
`-O0` has its own allocator (`regalloc::fast`), scheduler
(`schedule_in_order`) and extractor (`ExtractPolicy::FirstLegal`), so
`run_diff.sh` sees a bug in either half as a disagreement between levels. A new
pass with a cheap second form should get one.

The gate set is fixed: a new invariant goes inside a run that already happens. A
battery that grows every time something is learned stops being run between every
change, and one change at a time is what makes attribution possible.

## Known bugs

**Nothing open.** Every gate in `tests/gates.sh --full` is green.

The entry that used to stand here -- a register-sharing violation with no
behavioural symptom -- was a defect in the verifier's own inputs rather than in
the code it checked. See `docs/MEASURED.md`.

**A green corpus is evidence about the shapes the corpus has.** 682 of 1000
array-loop programs failed the first time a generator built any, with every
gate green (`docs/MEASURED.md`).

**Re-measure rather than trust that.** Entries have left this list without
anyone fixing them, and one went the other way -- a capacity failure that a fold
introduced. The files under `tests/fuzz/corpus/` are the durable artifact and
the seed is not, since `gen_c.py --seed N --shape S` only regenerates a program
until the generator changes.

**What the fixed ones are worth is the shape they kept having**, which is the
first thing to check on any wrong-value bug:

- **A block resolved an e-class to the wrong VReg** -- nine bugs, and the reason
  steps 1-4 of `docs/REGALLOC.md` exist. `BLITZ_DEBUG=regalloc`
  dumps the final assignment, and a value with several VRegs where only one has
  the right register is the signature. `BLITZ_DEBUG=paramsrc` prints the
  block-parameter form of the disagreement directly.
- **Liveness measured against one instruction order while another is emitted.**
- **A pseudo-op's position taken for its value's position.** `Op::BlockParam`
  and `Op::Param` are markers; every parameter of a block already holds its
  register before the block's first instruction runs, whether the phi copies on
  the edge wrote it or the caller did. `Op::is_param_marker` is the one place
  that says which ops these are.

`CLAUDE.md` and `docs/DEBUGGING.md` carry these with the techniques that found
them.

**A corpus pinned at the width where it stops failing reports its own width back
as a pass.** All three shapes read 30/30 while seven programs miscompiled, and
the `-O1` allocation bug in `fixed/args-seed310.c` needed seed 310 of `args`.
`run_fuzz.sh` defaults to 400 seeds of each generated shape.

## Decisions worth not relitigating

**Two kinds live here, and only one of them keeps.** A decision resting on a
*fact* -- what the ISA provides, what is sound -- does not expire: x86-64 will
not grow a flag-only ADD, and reusing a `sub`'s flags for a signed comparison
will not become correct. A decision resting on a *measurement* was taken against
the code as it stood, and the code moves. Those carry a **What would have to
change first** line, naming the condition their own entry already implies -- the
exploration-rules entry has had one all along, and it is the convention worth
following. Nothing here is a standing ban on thinking about a topic again; it is
a ban on re-deriving the same number by hand.

**Both failure modes have bitten, one session apart, which is why this note
exists.**

An entry going stale: capping loop-header padding at 8 bytes beat no cap
(`x2.797` against `x2.819`) and was written up as settled. After optimistic
coalescing took 28% of the copies out, the same comparison came back `x2.725`
against `x2.685` -- **inverted, by a change that had nothing to do with
alignment.** A padding budget is priced against the code it pads.

An entry over-reaching: "iterated coalescing is worthless here" is correct and
still stands, and it was being read as closing coalescing improvements
generally. It does not -- optimistic coalescing is a different technique, was
never measured, and landed for `-28.5%` copies. **Read what an entry actually
measured, not what it seems to settle.**

- **Exploration-shaped rules do not pay here, and the experiment has a number.**
  Written, measured, reverted. Two rules, both exact in wrapping arithmetic so
  neither needed the `nsw`/`nuw` flags: **distribution**
  `Mul(a, Add(b, c)) -> Add(Mul(a, b), Mul(a, c))`, the direction
  `distributive.rs` deliberately omits, and **reassociation**
  `Add(Add(a, b), c) -> Add(a, Add(b, c))`.

  | measure | result |
  | --- | --- |
  | cycles, geometric mean over 24 `live` kernels | **`+1.45%`, worse** |
  | kernels past the `~1%` noise floor, better | **1 of 24** (`funnel_mix`, `-1.2%`) |
  | kernels past it, worse | 4, two of them badly: `float_convert` `+19.1%`, `struct_fields` `+17.3%` |
  | `bench` instructions | 4 of 7 changed rows worse; `matmul` and `loop_nest` improve at `-6.7%` and `-6.4%` *copies* |
  | compile time over `bench` | 194ms to 226ms, `+16.5%` |
  | correctness | 348/348 differential with the `cc` oracle clean, so the rules are sound |

  **Two mechanisms, and the first one is the more interesting.**

  1. **They do not saturate.** Reassociating an n-term chain produces a grouping
     that is itself reassociable, so `changed` comes back true every round and the
     saturation loop runs its full 16 iterations over a graph that grows each
     time. Before the caller was changed to explore *once*, 4 of the 15 `bench`
     kernels did not finish compiling in 15 seconds. The class ceiling cannot
     brake it: `max_classes` is 500_000 and a kernel has a few hundred classes, so
     the guard is never reached while the CPU is. **So the equality-saturation
     framing does not even apply to the rules it is supposed to be for** -- the
     alternatives have to be *present*, which is one pass, not a fixpoint.
  2. **The cost model cannot price what they offer.** It prices nodes, and the
     distributed form's cost is in *register pressure* -- more values live at once
     -- which no per-node cost can see. `struct_fields` and `float_convert` are
     both cases where extraction took the distributed form and the allocator paid
     for it, `+10.1%` and `+1.2%` instructions for `+17%` and `+19%` cycles.

  **What would have to change first**: a cost model that can see register
  pressure, which nothing on this list provides -- the constant-materialization
  item that used to be cited here was about immediates and has landed without
  touching pressure. Do not write more exploration rules until one exists. The two that already pay -- commutativity and
  constant-multiply decomposition -- both offer alternatives whose cost *is*
  visible per node, which is now the distinguishing property rather than a
  coincidence.

- **A register-pressure check on the inliner is measured out, after four
  models.** The case where refusing an inline helps and the cases where it hurts
  are *indistinguishable in pressure terms*, so no arrangement of the arithmetic
  separates them. Do not attempt a fifth.

  What the four models were, and what each did:

  | model | result |
  | --- | --- |
  | charge the inlined side only | `lit` insts `-3.2%` spills `-26.1%`, `fuzz` `-1.9%` / `-24.9%`, **`bench` unchanged**, 61 rows worse |
  | require the call side to fit too | refuses nothing, zero changes anywhere |
  | compare overflow magnitudes symmetrically | `fuzz` `-4.8%` / `-30.2%`, `lit` and `bench` unchanged, 13 rows worse |
  | refuse where the enclosing loop already overflows by more than the callee adds | `live` `call_in_pressure` `-4.4%` insts / `-19.1%` reloads and `-3.7%` cycles, `bench` unchanged, **15 of 18 changed `fuzz` rows worse, to `+30.7%`** |

  The fourth is the one built on the right region: the values live across a call
  in a loop are the *header's* parameters, not the calling block's, and the
  calling block reports 5 where its loop carries 18. It gets both `live` kernels
  right -- `call_inlinable` inlines and keeps its `1.42x`, `call_in_pressure`
  refuses and takes the `3.7%`. Then `pressure-seed19` has callers overflowing by
  8 to 20 against callees bringing 4 to 6, which is the same shape as
  `call_in_pressure`'s 23 against 6, and refusing there costs `+28.7%`
  instructions.

  **Why no model can work**: the cost of refusing is mostly *lost optimization*,
  not pressure. Inlining lets constant propagation and DCE run through the call
  -- `args` seed 3 refused one inline and kept 187 instructions that would
  otherwise have folded, taking spills from 7 to 63. A pressure estimate cannot
  see that, and the two situations present identical pressure.

  **The asymmetry is the reason it is not worth more attempts.** Measured on
  `live`, inlining is worth `1.42x` where it wins and `3.8%` where it loses. A
  check that is wrong in the expensive direction once pays for every time it is
  right ten times over.

  Kept from the attempt: `tests/lit/live/call_inlinable.c` and
  `call_in_pressure.c`, which are why any of this has a cycle number --
  before them `live` had no inlinable call site at all. `src/compile/pressure.rs`
  stays for LICM, which is still budgeted by it.

  **The old criterion was also void, for an unrelated reason.** "Done when `-O1`
  beats `-O0` on all 15 `bench` kernels" became true when `-O0` moved to
  `regalloc::fast`, which puts every value in a frame slot -- `-O1` now wins by
  2 to 3x on every kernel without the inliner changing at all. A criterion
  another optimization level can satisfy was never measuring this pass.

- **`-O0` is not slower than `-O1`, and the reason it used to be is settled.**
  Compile time is `~(B*C)^0.86` with both levels on one curve, so `-O1` was
  never intrinsically cheaper -- it handed the same pipeline a smaller IR. DCE
  was the whole of it: on a 6048-line input it deletes 2519 of 3763 blocks and
  zero dead loads. The CFG half of DCE now runs at every level and the dead-load
  half stays on `-O1`. Do not re-open this as a profiling question.
- **Unreachable-block elimination is canonicalization, not optimization.** A
  block no path reaches costs the scheduler, splitter and allocator their full
  price for code that cannot run. Removing a dead *load* is the optimization,
  because it takes away a read of a value someone may want to inspect -- which
  is the same line gcc and clang draw at `-O0` for debug info.
- **Iterated coalescing is worthless here.** George & Appel's leverage is
  `simplify`, which removes every node of degree < k so the rest fall below the
  threshold the two tests are stated against. Simulated on the `bench` kernels
  it removes 62 of 165 nodes on `queens` and 80 of 297 on `hash_table`, and
  **zero** refused copies would pass afterwards: the survivors have their
  endpoints in the dense core, which simplification does not touch. Do not write
  the worklist allocator for this.

  **This is not an argument against optimistic coalescing, which landed and is
  worth `-28.5%` copies.** The two answers to a conservative test refusing too
  much are opposite: iterated coalescing makes the test *smarter* by improving
  the graph it reads, and optimistic coalescing *removes* the test and undoes
  what does not colour. Only the first was measured out.
- **Offset-aware alias analysis is in and its measured effect is close to
  nothing** -- one `lit` row moves and `struct_walk` goes the other way by 2.7%
  because better forwarding keeps more values live. The capability is real and
  `tests/lit/alias/forward_across_struct_field.c` covers it; the corpus cannot
  price it, because `gen_c.py` does not generate structs at all. That is a gap
  in the corpus, not a reason to revisit the pass.

  **What would have to change first**: `gen_c.py` generating structs. This
  number is a statement about the corpus, not about the analysis.
- **Real flag fusion is rejected, not deferred.** Reusing an earlier
  `X86Sub(a,b)`'s flags for a later `Icmp(cc, diff, 0)` is unsound for signed
  ordering across overflow. Eq/Ne and unsigned only.
- **Signed-ordering algebraic rewrites stay rejected** until nsw/nuw exists.
  Regression guards: `icmp_sgt_sub_zero_not_rewritten`,
  `icmp_sgt_add_const_zero_not_rewritten`.
- **x86-64 has no flag-only ADD.** SUB has CMP, AND has TEST, ADD has nothing;
  LEA computes without flags. The `Icmp(Eq/Ne, Add(a,k), 0)` -> `Icmp(Eq/Ne, a,
  -k)` rewrite is the answer for the common case. Do not revisit as an isel
  pattern.
- **`must_alias` is canonical e-class equality only.** "Same base" heuristics
  belong in `may_alias`. Hashconsing gives real must-alias for free.
- **LICM runs before the rewrite**, on the raw e-graph, so hoisted code still
  gets the full rewrite.
- **Forwarding runs pre-LICM; DSE runs post-forwarding.** Order is load-bearing.
- **Equality saturation converged in two rounds and was worth 0.39%**, which is
  why it was replaced by rewriting each node once at creation (`egraph::build`).
  The measurement that decided it:
  **What would have to change first**: a materially larger rule set -- this
  prices the rules that exist. Measured
  by setting `-O1`'s `saturation_limit` to 16, 8, 4, 2 and 1 and comparing the
  emitted code over `live` + `bench`: 16, 8, 4 and 2 are byte-identical (4390
  instructions, 15996 bytes) and 1 costs +17 instructions and +42 bytes. Nothing
  in the lit corpus hits the limit, and the loop exits on `!changed`, so 16 is a
  safety cap that costs nothing -- **do not tune it, and do not expect more
  rounds to find anything.** The rules are all "cleanup" rules, each an
  unambiguous improvement, and a rewrite that is always better does not need an
  e-graph to hold the alternative. What the e-graph is actually earning its keep
  as is the *instruction selector*: dumping multi-node classes shows they are
  projections and machine forms (`Add | Addr{scale:1} | Addr{scale:4} | X86Lea2
  | X86Lea3{scale:4}`), where the winner genuinely depends on context and the
  cost model has to choose. Average class size is 2.009 against Cranelift's
  measured 1.13, so blitz is in a wider regime than theirs -- see the
  exploration-rules entry above before concluding anything from that.
- **Extraction ignores shared substructure on purpose.** Optimal extraction over
  a DAG where a shared node is paid for once is NP-hard, by reduction from
  weighted set cover (Fallin, 2026). `extract` is bottom-up dynamic programming
  that costs each use independently, which is the same call Cranelift made after
  proving it. Not a gap, and not worth an ILP solver.
- **Cost-based extraction picks the instruction form.** Isel rules add every
  legal alternative to the class and let cost decide; no manual selection logic.
- **There is no `ror` or `shrd` isel form.** `ror k` is `rol (w-k)` in the same
  encoding size and `shrd y,x,w-k` computes the same bits as `shld x,y,k`, so
  the pairs differ only in which operand the destructive form consumes and
  extraction has no basis to prefer either.
