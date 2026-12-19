# Blitz Roadmap

## Goal

Produce the best possible x86-64 machine code. Blitz targets **one** ISA on
purpose: the optimizer can reason natively about addressing modes, flags, LEA,
multi-output instructions, and uarch behavior instead of laundering everything
through a target-neutral IR. Anything a portable backend has to generalize away
is fair game here.

The measure of success is how fast the emitted code runs against `gcc -O2` /
`clang -O2` on the same input, in CPU cycles.

**Where that stands: `x1.72` against `gcc -O2` and `x2.20` against `clang -O2`**,
geometric mean of the per-program cycle ratio over the 24 `live` kernels, from
`bash tests/run_perf.sh` (gcc 14.2, on a Zen 3 Ryzen 5 5600). Worst is
`byte_copy` at `x6.43`, then `matmul_rt` at `x3.70` and `state_machine` at
`x3.53`.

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

**IPC is not a goal either.** `run_perf.sh` prints it because it says *why* a
kernel is slow -- high IPC with high cycles is too much work, low IPC with high
cycles is stalls -- not because more is better. A compiler emitting more, cheaper
instructions raises IPC while doing more work.

Correctness is a precondition, not a tradeoff against that. An aggressive
single-target optimizer has more room to be subtly wrong than a conservative
portable one, so the correctness infrastructure in P0 is part of the goal rather
than overhead against it.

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

## Where the 2x actually is

**Read this before the queue.** `x2.104` against `gcc -O2` is the number the Goal
is written against, and it is not spread evenly. The sensitivity of the geomean,
each kernel brought to the corpus median of `x1.74`:

| action | geomean |
| --- | --- |
| a uniform `-3%` on every kernel | `-3.0%` |
| `byte_copy` alone (`x13.44`) | **`-8.2%`** |
| the top three outliers | **`-14.6%`** |
| every above-median kernel | `-29.0%` |

**A uniform `-3%` is the shape of every entry the queue below used to open
with.** One kernel is worth more than all of them, so the queue is ordered by
this table now and not by tier.

Splitting the outliers by cause, using `gcc`'s packed-SIMD share of `main` beside
blitz's spill-and-reload share of its own instructions:

- **`gcc` vectorizes, worth about `-13%`**: `byte_copy` (58% packed, 171 packed
  instructions), `struct_fields` (57%), `mixed_width` (36%).
- **Spill traffic, worth about `-7%`**: `sort_search`, **59% of whose 377
  instructions are a spill or a reload**, at `x4.12`; `early_exit` at 42% and
  `x4.19`. These two are the worst kernels vectorization does *not* explain.
- **Recomputed address arithmetic**, `204 of 1784` instructions in the innermost
  loop bodies -- real, and four routes to it are now measured as losses. Only
  loop strength reduction is left.

Neither of the first two was in this document before 2026-08-08 and
vectorization was in it nowhere at all, as a goal or a non-goal. Two caveats the
table cannot show: the packed share is measured over all of `main` rather than
localized to the inner loop, and a heavy spill share does not always mean slow --
`accum_pair` is 47% spill traffic at only `x1.99`, which is the static-count
lesson from the other side.

## Register allocation is the binding constraint, not a third-tier concern

**`P3` is mis-tiered and five measurements say so.** Each of these is a transform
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

So `P1` is not reachable while `P3` costs this much: the optimizer gaps are real
and the price of collecting them is set here. The literature frames it the same
way -- register allocation and instruction scheduling are standardly described as
contradicting optimizations, and blitz runs a pressure-blind DAG scheduler into a
Chaitin-Briggs colourer whose spill pass is spill-everywhere.

**The order is *not* backwards, and an earlier draft of this section said it
was.** `split.rs` is already the spill-before-colour pass Braun-Hack (CC 2009,
*Register Spilling and Live-Range Splitting for SSA-Form Programs*) describes:
pressure-driven, run ahead of allocation, and gated on a real colouring probe
(`spill_rounds` of 0). `allocate_global`'s colour-then-spill loop is the
*fallback* for what the splitter could not relieve, not the primary path. So the
Braun-Hack import that looked available here is the eviction **rule**, not the
ordering -- and the entry below is what happened when that rule was tried.

## Start here

**`P0`..`P4` under Priorities is the only numbering in this document.** This
section is the queue: what to pick up next, in order, each entry naming its tier
rather than restating it. Take them top to bottom.

- **Loop placement against Zen 3's op cache (P2).** Header alignment is to 16
  bytes. Deleting one dead `lea` from `branchy_filter` cost `+33%` cycles with
  5.5% fewer instructions and unchanged branch misses: front-end stall cycles
  went 24M -> 84M and op-cache-to-I-cache mode switches 4M -> 15M
  (`perf stat -e stalled-cycles-frontend,ic_oc_mode_switch.oc_ic_mode_switch`).
  `struct_fields` moved `+10%` on a same-count change with no front-end
  difference, so not every swing is this one. Measure what a 32- or 64-byte
  hot-loop alignment does across `live` before believing any single-kernel
  cycle swing of this size.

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

- **The acyclic e-graph, Phases 3-5** (`aegraph.plan.md`): CFG passes record
  aliases instead of merging, then use counts, then extraction that can see
  register pressure -- the cost the reassociation experiment lost `+1.45%` to.
  Phases 1-2 have landed: rules fire once per node as the graph is rebuilt,
  cycle-neutral, compile time `-8%` on a 3193-line input.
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
    tried and reverted at `+3.68%` cycles; see the closed entry. The update and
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
  instruction selection's -- see the closed entry below before pricing a copy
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
machinery without reading `docs/internal/refactor-roadmap.md` first.** It is
finished as work and is now the record of what eleven steps measured --
including the predictions that were wrong, which is what stops the next attempt
repeating them.

## Closed, and what they measured

These stay because what they measured is the reason the next attempt should not
start where they did.

### ~~A two-address cost model~~

**Reverted, and the reason generalizes past this change.** x86-64 arithmetic is
two-address, so `lower.rs` emits `mov dst, src` whenever the result did not get
its first operand's register: **239 of the 4953 instructions over `bench` and
`live`, 4.8%**. Extraction cannot see that copy, so it prices `add` below `lea`
and prices `PureOp::Addr` at 0 even where nothing folds it. Teaching it to see
the copy -- the operand's use count from a first extraction pass, the ABI's pin
on a returned value, an `Addr` charged as the `lea` it becomes -- does remove
them:

```
copies -5.60%   instructions -0.51%   bytes -0.16%   (279 rows down, 200 up)
cycles vs the same tree:  +3.68% geomean over the 24 live kernels
array_stride +24.7%   call_inlinable +18.8%   float_convert +18.1%   matmul_rt +14.5%
```

**A register-to-register `mov` is not an instruction in the cost sense.** Every
core with move elimination retires it at rename: no execution port, no latency,
only a slot in the front end. A `lea` is a real µop on the address unit, and the
three-operand forms with an index and a displacement are the slow ones. Trading
the first for the second loses, and the instruction count says the opposite --
which is the same inversion `run_perf.sh` exists for, arriving from a new
direction.

**Two mechanisms behind the worst rows, both worth knowing on their own.**
`i = i + 1` on a loop-carried counter is one instruction *because* the
destructive form lets coalescing fold the phi copy into it; choosing the
three-address form there emits `lea eax,[r8+1]` and then a `mov r8d,eax` to put
it back, so the rule that exists to remove a copy adds one. And `x * 7` went
from `shl; sub` to `imul`, because `imul r, r, imm` is the non-destructive form
-- undoing a choice this document already records as worth 1.1% of cycles.

**What is left, if anything.** The `Addr`-priced-at-0 half is real and separate:
an address that is a block argument is a `lea` and nothing says so. Alone it
measured `-0.04%` instructions, so it is a correctness-of-model fix with no
payoff, and the case that wants it -- `p + 4` on a strength-reduced pointer --
is better fixed by making the update and the parameter share a register than by
pricing.

### Loop strength reduction, written and off

`compile::lsr` turns an address recomputed from the induction variable into a
pointer the loop carries. It is correct -- 357 differential comparisons, the
`cc` oracle, the saved corpus and 602 generated programs all pass under
`BLITZ_VERIFY=strict` with `BLITZ_PASSES=+lsr` -- and it is **off at every
level**, because it loses on every row it changes:

```
+8.1% instructions, +10.6% bytes over the 5 programs it touches
struct_walk  +26.1% insts, reloads 2 -> 9      matmul  +2.4%
```

**This is the eighth transform reverted for what the allocator charges rather
than for being wrong**, and it is the one whose entry in this document predicted
otherwise: "it replaces the recomputation with a recurrence on a value that is
already loop-carried, so no new value becomes live". That is false as stated.
The index is still what the loop's bound is tested against, so the pointer is
carried *beside* it and the loop's live set grows by one. The queue entry above
now names the two pieces that make the sentence true.

**Two findings worth keeping even if the pass is never turned on.** A
loop-invariant value threaded through an inner header as a block parameter --
`n` and `i` in `a[i*n + k]` -- is not invariant to
`licm::is_class_loop_invariant`, whose rule is that every parameter of a
loop-body block is loop-defined. That rule is right for the recurrence and wrong
for everything riding beside it, and taking the delegated answer left the pass
with nothing to reduce anywhere. And **a scaled index is part of every load and
store's encoding**, so the textbook win is much narrower here than on a
load/store architecture: `a[i]` costs one `movsxd` and reducing it trades a free
expression for a live register. What is left is the subscript the addressing
mode cannot hold.

### ~~Where the trace goes when it runs out~~

**Landed.** `block_layout_order` resumed a dead trace from the first unvisited
block in RPO, which is depth-blind: on a nested loop RPO offers the function's
exit before the outer latch, so the return was laid between the inner loop and
the outer latch and both loops ended on a branch *out* over it. A trace now
keeps the successors it passes over and resumes from the deepest of them when
that is strictly deeper than what RPO offers, most recently passed over breaking
the tie.

**The gate is `strictly deeper`, and equal depth must go back to RPO.** Resuming
from the most recent block unconditionally reverses the arms of an `if`/`else`
chain against the order their branches were laid out to expect -- they are all
one depth, so nothing distinguishes them but RPO.

```
177 -> 98 unconditional jumps over live+bench   bytes -0.18%   insts +0.02%
cycles vs gcc -O2: -0.32% geomean over 24 live kernels (-0.76% ex state_machine)
```

**`state_machine` alone reads `+10.5%`, and it is placement luck rather than the
ordering.** Instructions, retired branches, taken branches, mispredictions, BTB
levels and fetch stalls are all equal between the two layouts; only the
addresses differ. Shifting `main` by one cold block flips the sign
(`+10.9%, -16.1%, +4.4%, +10.5%, +8.9%` over five shifts), so a single reading
of that kernel measures where its loop landed. **Any layout change needs the
perturbation before a per-kernel number is believed.**

### ~~Reload reuse~~

**Landed** (`721c58e`). Both spill paths reloaded before every use with a VReg
each, deduplicated only across the operands of a single instruction, so a
slot-routed block parameter read at three consecutive instructions was loaded
three times into three registers -- one slot on `live/early_exit.c` had one store
and nine reloads.

Reuse is bounded to a **run of contiguous uses**, and that bound is the safety
argument rather than a tuning knob: three point-segments covering three
consecutive points hold one register at each of them, and one segment spanning
those points holds one register at each of them, so the pressure is identical and
the loads are gone. A call ends a run, because surviving one costs a callee-saved
register or a second spill.

```
66 rows change:  insts -468   reloads -497   spills +0
cycles vs gcc -O2  x2.104 -> x2.103   (inside the band)
```

Cost: one extra copy on 16 rows and one extra instruction on one program whose
bytes fall anyway -- a longer reload range leaves coalescing slightly less room.

**Unbounded reuse is a different change and it fails outright**: it cost
`regalloc/verify_register_sharing_xmm12.c` its compile, `xmm_overshoot=1` after
ten spill rounds. That is worth understanding rather than working around --
**spill-everywhere is the textbook baseline precisely because short ranges are
always colourable**, so lengthening them re-creates the problem the spill was
solving, and the value being lengthened is already spilled, leaving the allocator
no remedy but to spill it again.
`spill::tests::a_gap_between_uses_reloads_again` pins the bound.

**Note where the sites were.** All 118 are the splitter's, not
`insert_spills_global`'s: applying the same reuse in `spill.rs` alone changed **0
of 1010 rows**, because contiguous uses do not occur in that pass's domain.
`BLITZ_DEBUG=slots` names the owning pass per slot and is what settles this in one
run -- every slot in `early_exit` reads `splitter`.

### ~~Belady's rule for the spill victim~~

**Measured four ways, all worse, reverted.** `split::score_victim` is
`live_range_length / 10^loop_depth`, and this document records its failure: on
`regalloc/array_spill_frame_corruption.c` it picks a value stored once and
reloaded 23 times. Furthest-next-use is the textbook answer and it loses here.

| metric | composition | insts | spills | reloads |
| --- | --- | --- | --- | --- |
| *baseline*: whole-block range length | `/ 10^depth` | — | — | — |
| Belady next-use distance | `/ 10^depth` | `+240` | `+113` | `+327` |
| Belady next-use distance | lexicographic `(depth, dist)` | `+168` | `+139` | `+227` |
| relief from the overshoot point | lexicographic | `+208` | `+153` | `+239` |
| whole-block range length | lexicographic | `+92` | `+90` | `+140` |

**The last row is the isolation and it is the point**: holding the metric at the
baseline and changing only the composition still costs `+92`/`+90`/`+140`, so most
of the damage is the *composition*, and Belady's metric costs a further `+76`
instructions on top of it. Both halves lose independently, which no single-variant
attempt would have shown.

Two things this establishes:

- **The divisor is load-bearing and is a graded tradeoff, not a tiebreak.**
  `range / 10^depth` lets a value with a very long range outrank a shallower one;
  ordering depth first makes depth absolutely dominant, and that is worse. It also
  cannot be replaced naively: a live range is 50 to 500 instructions and a next-use
  distance is 1 to 20, so the same division sends every in-loop candidate to zero
  and the choice falls through to the tiebreak.
- **Belady is the wrong objective for this allocator.** It evicts what costs least,
  which is optimal for a cache where every eviction costs the same. The splitter's
  constraint is *pressure* -- it has to make a point colourable -- so the value
  occupying a register over the longest stretch is the one whose removal relieves
  the most interference. Cost is secondary here, and `live_range_length` is a
  relief metric. The point-relative version of relief was tried too (fourth row)
  and is also worse, so even localizing relief to the overshoot loses.

**What is left**: the recorded `array_spill_frame_corruption.c` failure is real and
none of this fixes it. A replacement has to beat the baseline's numbers on `fuzz`,
which is where the splitter actually fires -- `live` barely moves in any variant.
Three directions are now closed by measurement rather than one: the Chaitin ratio
(use count, three attempts, 35 regressed rows against 12), Belady's distance, and
depth-first ordering.

### ~~Correcting LICM's pressure estimate~~

**The overcount is load-bearing. Written, correct, measured, and reverted.**

`compile::pressure::concurrent_demand` is a loop's carried values plus the
widest single point in its body, and it takes the carried set as `&[Type]` --
a count, with no identity. So the widest-point scan cannot tell that the values
an op names are the carried ones, and **a loop's back edge names all of them at
once**: a `Jump` forwarding every one of the header's parameters is the widest op
in most loop bodies. `matmul_rt`'s `k` loop carries 7 values and reads
`demand gpr=16`.

That is a 2x overcount against a 14-colour file, so `room` is 0 and the pass
refuses everything. Measured over the 24 `live` kernels: **`room gpr=0` on 98 of
118 loops, 32 of 927 proven invariants hoisted (3.5%), and 16 of 24 kernels hoist
nothing at all.**

Passing the header's parameter *classes* and excluding them from the widest point
fixes the estimate. All four gates stay green -- 1036 unit, 594 lit, 357
differential with the `cc` oracle, 152 `abi` and 3x400 generated -- and hoists go
to **175 of 927, with 1 kernel of 24 left at zero**. Then:

```
live   17 of 20 changed rows regressed   fuzz  30 of 31 changed rows regressed
cycles vs gcc -O2   x2.104 -> x2.209   (+5.0%)
```

`mixed_width` `x3.99 -> x6.10`, `matmul_rt` `x3.70 -> x4.15`, `state_machine`
`x3.48 -> x3.89`, `early_exit` `x4.19 -> x4.66`; `transpose` and `array_stride`
were the only gains. Spills rise with the hoists, which is the mechanism
`within_budget` already documents: hoisting turns a short in-block range into one
live from the preheader to the last use, and the allocator pays.

**So the budget is a tuned throttle, not a pressure model, and the overcount is
where the tuning lives.** Correcting the arithmetic without re-tuning the
throttle moves the pass to the behaviour its own docstring calls "what makes this
pass a net loss". Anything that touches `concurrent_demand` has to re-derive the
threshold in the same change, and be measured on cycles rather than on hoist
count -- 5.5x more hoists is what losing 5% looks like here.

**What this does not rule out**, and is the one hypothesis left: exempting only
the **rematerialization-free** invariants from the budget. `within_budget`'s
docstring prices a hoist as "a spill and one reload per use", which is true of a
value whose recomputation needs live inputs and false of `lea r, [rsp+disp]` and
of an `Iconst` -- neither reads a register, so the allocator recomputes either
for free and the spill never happens. `invariant_subtree_size` sorts both last
for being leaves, so today they are the candidates that never get room, and the
frame-address `lea` is 72 of the 204 recomputed instructions in `live`'s inner
loops. **That hypothesis was then built, and the entry below is what it
measured.** It is wrong, and its error is the interesting part.

### ~~Exempting the rematerializable classes from the placement threshold~~

**Measured and reverted, and it settles the whole hoisting family.**

LICM is not even the pass that decides this. `linearize::class_placement`
re-emits any class whose extracted node costs at most `PLACEMENT_MIN_COST` in
every block that names it, and `lea r, [rsp+disp]` costs about 1 -- so a LICM
hoist of a frame address is undone downstream and the entry above could not have
collected it whatever the budget said. Read that before building anything here.

Exempting the rematerializable classes from that threshold does reach it: the
frame-address `lea` in `live`'s innermost loop bodies goes **72 to 25**. All the
correctness gates stay green except one, and the exception is the tell --
`linearize::tests::a_cheap_class_named_by_both_arms_is_re_emitted_in_each` pins
this exact policy, and the repo had already written the argument down in
`invariant_subtree_size`: hoisting a value the allocator remats for free "spends
a register to save nothing".

```
live   38 of 48 rows changed, 15 regressed    fuzz  130 changed, 57 regressed
cycles vs gcc -O2   x2.104 -> x2.302   (+9.4%)
```

`state_machine` `x3.48 -> x5.52`, `byte_copy` `x13.44 -> x17.36`, `matmul_rt`
`x3.70 -> x4.46`. Worse than the entry above, which was already a loss.

**Rematerialization-freedom bounds the cost of spilling the hoisted value, not
the cost of the colour it occupies while it is not spilled.** That is the whole
error, and the "bounded downside" argument is wrong for that one reason: the
placed value holds a register, the value it displaces is *not* the one that gets
rematerialized back, and the allocator's victim choice is not obliged to undo the
trade. Total instructions in `live`'s innermost loop bodies went **up**, 1784 to
1948, while the `lea`s came down -- the displaced traffic, visible before any
cycle count was taken.

**Three routes to the recomputed address arithmetic have now been measured and
all three lose**: this one, the loop-depth weighting of the same threshold, and
folding the `lea` into the addressing mode. The `204 of 1784` is real; what is
ruled out is collecting it by *moving the computation*, because every such route
lengthens a live range and the allocator charges more than the instruction was
worth. **Loop strength reduction is the one remaining route and the only one that
is structurally different**: it replaces `base + i*4` with a pointer that is
already loop-carried, so nothing new becomes live and there is no register to
lose. That is the argument for ranking it first, and it is now an argument from
three measurements rather than from its name.

### ~~Finish the `-O0` allocator~~

**It is the `-O0` default** (`regalloc::fast`) and it is correct.
`BLITZ_PASSES=-fast-regalloc` puts `-O0` back on the colouring path, and
`+fast-regalloc` puts `-O1` on the slot path; either is the comparison to reach
for when an allocation looks wrong.

**The model.** Every value gets a frame slot; before each instruction its
operands load into fresh VRegs, the instruction writes another, and that stores
back. Nothing is held across an instruction, so no live range outlives one
expansion and a handful of registers serves the whole function. Fresh VRegs are
also how it fits `assignment`, which has one entry per VReg.

**Why it exists**, now that capacity failures are closed and it is not needed to
rescue anything: `run_diff.sh`'s `-O0`-vs-`-O1` leg is blind to anything equally
wrong at both levels, and while both levels shared an allocator the component
the bug priors rank first was the one that comparison could not see.

It is also 1.41x faster at `-O0` (211.7ms to 150.5ms on a 6048-line input),
because it skips the pressure splitter. An allocator holding nothing across an
instruction has no pressure to relieve; the only shape it cannot place is one
instruction reading more operands than the machine has registers, which no split
helps.

**State, 2026-08-07.** `-O1` output is byte-identical to before the allocator
landed, at every one of 780 identity comparisons.

```
unit    1010/1010          lit      546/546
diff    335/335 matched    0 differed        (cc oracle 335/335)
corpus  16/16, nothing open
fuzz    mixed 400/400   args 400/400   pressure 400/400
```

**The bugs were one class, not a list**: an op that *names* a value the
every-value-in-a-slot model cannot hold. EFLAGS, which no store reaches; a pair
VReg, which holds neither of the halves it names; a jump's arguments, which
must not each cost a register; an ABI register, which is where a value has to be
*at a call* rather than a property it carries everywhere; and `idiv`'s operands.
A scratch also has to carry the type of the value it stands in for, or lowering
sizes the instruction 64 bits wide by default.

**It found its first bug in the `-O1` allocator immediately**, which is what it
is for: a function parameter is in its register before the function's first
instruction runs, and `Op::Param`'s shadow was not modelled the way
`Op::BlockParam`'s was, so a splitter store took RCX while it held the fourth
argument (`tests/fuzz/corpus/fixed/args-seed310.c`).

**Two models are already ruled out; do not start on either.** A whole-live-range
linear scan cannot work under one-register-per-VReg: a value live in an early
block and a late one holds a register across everything between, block
parameters cannot be spilled, and a loop-heavy function runs out with nothing it
may take -- on `bench/sieve.c` in round 0, before any spilling. Pre-spilling
every cross-block value first is worse (refusals 55 to 67), because spilling
converts a spillable value into reloads and a reload cannot be spilled in turn,
so the pressure is relabelled rather than removed.

### ~~The last capacity failure~~

`args` seed 88 compiles, and **200 seeds a shape is clean on all three for the
first time**: `mixed` 200/200, `args` 200/200, `pressure` 200/200. (At 400
seeds a shape, which is what `run_fuzz.sh` now sweeps by default, all three are
clean too.)

What closed it was not a fifth attempt at the spill loop. The splitter models
the registers a call takes away (`callee_saved_budget`) and modelled nothing at
all for a division, where the allocator clobbers RAX and RDX as the dividend.
Its own comment states the invariant that breaks -- *"must match what the
allocator uses, or the splitter measures a different graph than the one being
coloured"* -- so it reported functions as fitting that the colouring could not
place, and left the spill loop to fail on them. Giving a division the same
treatment as a call costs `+0.67%` instructions and `+0.93%` bytes over 107
changed rows, and `live` does not move at all.

**This is the same shape as the `-O0` allocator's third step**, arrived at from
the other end: a pre-pass relieving pressure against a different graph than the
allocator enforces. It was under-relieving here rather than over-relieving.

### ~~The allocator's liveness disagrees with the emitted code's~~

**It did not.** `verify_register_sharing` was reading one of its inputs from a
copy taken before the allocator's spill loop, and `BLITZ_VERIFY` is green at
both `1` and `strict` across all 560 lit tests now that it derives that input
itself.

The input is the terminator half of liveness -- what each block's terminator
passes to its successors. `barrier::terminator_uses` states the rule in its own
doc comment: the set is a function of the schedules at the moment it is asked,
because every pass that rewrites an operand rewrites it there. `main` in the
reproducer needs one spill round; that round rematerialized a double a terminator
passed and renamed the argument, so the pre-loop copy named a VReg whose real
range ends at its `XmmSpillStore`. Carried to the block exit instead, it read as
live across the whole tail of block 2, and the value that legitimately held
XMM13 there read as a clash. `allocate_global` had already been bitten by exactly
this and recomputes the set every round; the verifier took the stale one.

**What it cost to find**: one probe, printing the reported pair's defs, uses and
membership in both the stale and the freshly-derived set. Two lines of output
settled it -- `def block 2 [148]`, `use block 2 [149] Pseudo(XmmSpillStore(193))`,
`stale phi_uses[2] names it`, and no final `phi_uses` naming it at all.

**The fix is the parameter's removal**, not a check on it. A caller cannot pass a
stale set to a function that does not take one.

**The lesson is the one the entry above it already carried**, arrived at from the
verifier's side: a *check* built on a snapshot is as wrong as a *pass* built on
one, and it is worse, because a red gate with no behavioural symptom is read as a
bug in the component it names. This entry sat at the top of `P0` for three
sessions as an allocator bug. Related sub-item it also carried, now stale: the
pre-coloring conflict assertion exists (`coloring::check_precolorings`, under
`BLITZ_VERIFY`), and `interval_color` no longer exists to need one.

### ~~Copies were a third of what blitz emitted~~

**The fix was optimistic coalescing.** Over the `bench` kernels, counted off
the disassembly so blitz and the references are counted the same way: blitz
went from **709
register-to-register moves in 2379 instructions (29.8%) to 599 in 2340
(25.6%)**, against `gcc -O2`'s 429 in 2388 (18.0%) and `clang -O2`'s 299 in
2791 (10.7%). **The surplus over gcc fell from 280 copies to 170**, and
blitz went from 9 instructions behind gcc on this corpus to 48 ahead.

Across all four corpora: **copies `-28.5%`, instructions `-5.6%`, bytes
`-2.6%`**, spills and reloads within 1%. Cycles over the 24 `live`
kernels: `x2.725` to `x2.685` against `gcc -O2`, two samples each
reproducing to 0.15%. `branchy_filter` `-26.4%`, `sort_search` `-16.0%`,
`call_inlinable` `-12.1%`.

**The measurement that turned it around.** The roadmap read the 585
non-two-address copies as "phi copies on edges, entry parameter moves and
argument setup" -- which was an inference from `copies - two_addr`, not a
measurement. `trace::classify_copies` measures it, and on `bench` the three
named sources are 289 edge, 31 argument and 5 entry: **44% of the total,
with the largest single bucket unaccounted for.** The `coalesce` declines
then named the real cause: over `live`, **986 of 2476 candidate copies were
refused by Briggs and George while only 5 pairs genuinely interfered.**
Almost every surviving copy was a conservative test declining to predict,
not a merge that was unsafe.

So the fix is Park & Moon's: merge every copy whose endpoints do not
interfere, and where the colouring then does not fit, throw the attempt
away and retry with the implicated merges denied. `coalesce` no longer
guesses at colourability and `allocate_global` owns the retry.
**This is not the iterated coalescing that Decisions retires** -- George &
Appel's leverage is `simplify`, which was simulated and buys nothing here.

Retrying from the original schedules rather than patching the failed
attempt is what makes it sound: a merge renames a VReg in every schedule,
every block-parameter set and every precoloring, and the spill rounds after
it are stated in the post-coalesce numbering, so there is no "undo one
merge" that leaves the rest consistent. `SlotAllocator::rollback_to` gives
back the frame slots a discarded attempt committed.

**One program needed the retry**, and it is why aggressive-without-undo is
not the answer: `args` seed 164 stopped compiling outright
(`gpr_overshoot=1`, the over-budget value a block parameter, nothing
spillable). One un-coalescing round -- 5 merges denied -- and it colours.
Nothing else in `lit`, `bench`, `live`, the corpus or 1352 generated
programs needed a second round.

**Then `cp_other` turned out to be one thing, and it was an
interference-graph bug.** A pair-producing x86 op keeps its result in the
pair VReg and `Proj0` reads it out, so lowering emits `mov proj, pair`
unless the two share a register -- and `Op::two_address_src` did not name
`Proj0`, so the graph gave every projection's result an edge to the very
value it is a copy of. **The graph asserted that a value and its own copy
cannot share a register**, which also put the copy beyond coalescing's
reach, since a pair whose groups interfere is refused. It is the same
defect `interference.rs` already documents for two-address ops, on a
different op.

`interference::result_shares_operand` is now the one predicate, read by the
graph and by the coalescing candidate list so a pair offered to one is
never forbidden by the other. A division is the exception and is why this
cannot be a property of `Op` alone: `X86Idiv`/`X86Div` leave their results
in RAX and RDX, so the projection copies out of a fixed register and the
pair VReg holds nothing.

Over `bench`: copies **585 -> 371**, instructions **2062 -> 1857**; over
`live`, copies **1071 -> 472** and instructions **4060 -> 3455**. Across
the corpora, **copies `-36.6%`, instructions `-6.4%`, bytes `-2.7%`, and
not one of the 288 changed rows got worse on instructions.** Cycles
`x2.685 -> x2.489`.

**This is where the item's own claim came true.** On `bench` blitz now
emits **385 copies in 2138 instructions against `gcc -O2`'s 429 in 2388**
-- fewer copies than gcc, at the same 18.0% rate, in 250 fewer
instructions. Eight `lit` tests changed, all of them pinning a
three-operand `lea` that existed to dodge a copy blitz no longer makes:
`lea x,[x+1]` is now `inc x` and `lea x,[x+y]` is `add x,y`.

What remains in `cp_other` is 150 of 371 on `bench`, no longer one shape.

### ~~Folding a stack slot into the addressing mode that reads it~~

**Written, correct, and measured out.** `lea r, [rsp+d]` followed by
`mov [r + idx*s], v` is `mov [rsp + idx*s + d], v` in one operand -- x86 encodes
`base + index*scale + disp` and `RSP` is a legal base -- so the `lea` need not
exist. 78 of the 3295 instructions in `live`'s loop bodies were exactly that,
recomputing a loop-invariant frame address every iteration.

It cannot be an e-graph rewrite: a slot's frame displacement is fixed by the
frame layout and nowhere earlier, which is why `PureOp::Addr` takes its base as
a register operand at all. As an `emit::peephole` pre-pass it works, and it took
`lea [rsp+disp]` in `live`'s loop bodies **from 78 to 23** -- the survivors are
the ones whose register has a use that is not an address base, a call argument
being the common one, where folding would add a displacement to each access and
leave the `lea` alive anyway. The pass is all-or-nothing per `lea` for that
reason.

```
insts   lit -1.1%   bench -1.1%   live -3.0%   fuzz -0.2%
bytes   lit +0.6%   bench -1.8%   live -1.9%   fuzz +0.6%
```

**Cycles do not follow, and that is what settles it.** Back to back on one
machine under one load, with each binary verified by a property only its own
version emits: **fold on `x2.216`, fold off `x2.208`**, and a separate earlier
sample read `x2.215` against `x2.206`. Twice on the wrong side of a band that is
about `0.5%`.

The mechanism is in the byte column. `[rsp + idx*s + disp]` needs a SIB byte and
a displacement where `[r + idx*s]` needed neither, so several accesses can cost
more bytes than the one instruction saved -- and a loop body that is bigger in
bytes while smaller in instructions is not obviously faster. `bench` and `live`
do gain bytes, and neither gains cycles.

**Do not rewrite this expecting a different answer; measure the byte column
first.** What would have to change for it to pay: an accounting that says the
front end, not the instruction count, is what a tight loop is bound by -- which
is a measurement this repo does not currently take.

### ~~Weighting class placement by loop depth~~

`linearize::class_placement` decides whether a subtree is emitted once above its
users or re-emitted in each block that names it, and the gate is a static
`cost > 5.0` -- the splitter's price for the one spill store and reload that
hoisting risks. **It reads no frequency at all**, so a subtree re-emitted inside
a loop is priced as if it ran once.

Weighting both sides by `2^depth`, the same reading `phi_removal` and the
splitter give `cfg::spill_weight_depths`, **loses**:

```
lit     3 rows  insts +4.2%  copies +29.9%   3 of 3 changed rows regressed
fuzz   22 rows  insts +3.3%  copies +10.6%  22 of 22 regressed
live    6 rows  insts +0.3%
bench   2 rows  insts -3.4%
```

It fails for the reason unrestricted placement failed and the arithmetic is the
same one: hoisting converts a short range inside one block into a range live
from the dominator to the last use, and the allocator pays. Weighting by loop
depth hoists *more*, so it moves further into that failure and only `bench` --
the corpus whose kernels a reference compiler can fold -- comes out ahead.

**What this rules out for the invariant `lea [rsp+disp]`**: the answer is not
to hoist it. The address is `[rsp + idx*scale + disp]`, which x86 encodes in one
operand, so the instruction should not be emitted at all. See the open item.

### ~~A constant multiply had no immediate form~~

`imul r, r/m, imm32` is the 3-operand signed multiply, `MachInst::Imul3RRI`
existed and encoded, and **nothing emitted it**. `X86Imul3` lowered to
`mov dst, a` then `imul dst, b`, so every multiply by a constant no
shift-and-lea decomposition reaches cost three instructions: the `mov` filling
a register with the constant, the `mov` the destructive form needs, and the
multiply. It shows up in nearly every kernel -- `mov r14d, 0x35; imul r15d, r14d`
in `byte_copy`'s inner loop.

`MachOp::X86ImulI(i32)` joins the immediate forms `apply_alu_imm_isel` already
builds, and it is **the one that is not two-address**: it reads its operand and
writes a different register, so it replaces all three instructions with one.
That is also why it needed no discount to win -- the constant's `mov` is charged
to the register form by `operand_needs_register`, and the destructive `mov` is
one instruction the immediate form simply does not have.

```
bench   5 rows  insts -3.4%  bytes -3.7%  spills -3.0%  copies -6.5%
live   46 rows  insts -2.3%  bytes -1.8%  spills -1.5%  copies -5.9%
lit    26 rows  insts -0.8%  bytes -0.6%                copies -2.1%
fuzz  102 rows  insts -0.3%
```

One row regressed, `functions/variadic_call.c` at `-O1` by two bytes and one
copy, with its instruction count unchanged and its `-O0` row `-1.8%`.

**Cycles are flat at the geomean**: `x2.206` against `x2.212` and `x2.214`,
inside the run-to-run band, even though the instruction counts move 2-3% on the
two loop corpora. Third change in a row where the two metrics disagree, and the
reason is the same each time -- an instruction removed from a body that is not
the binding constraint costs nothing to remove and buys nothing back.

**The strength reductions still win where they apply**: `x * 2`, `x * 3`,
`x * 8` and `x * 12` emit no `imul` at all. This is what is left over, which is
the shape of an isel gap worth closing -- the decomposition rules were doing
their half and nothing did the other.

### ~~Everything was live at a `ret`~~

`emit::dead_inst` removes an instruction whose only effect is a register write
nothing reads, and it exists because lowering folds an address into the
addressing mode of the load or store that uses it -- when every consumer folds,
the `lea` is left with nothing reading it. **It was declining to remove almost
all of them**, for two reasons that are the same mistake in different places.

**A callee-saved register is not live at a `ret`.** The pass marked every
register live out of a successor-less block -- caller-saved, callee-saved and
XMM. But a callee-saved register's value belongs to the caller and the epilogue
restores it with a `pop` that overwrites whatever this function put there, and a
caller-saved one is not expected back at all. What survives is the value being
returned and `RSP`.

**`RBP` is only the frame pointer when there is one.** It was excluded
unconditionally on the grounds that the frame layout owns it. That holds while
the frame pointer is in use; blitz omits it by default, and then `RBP` is an
ordinary allocatable register whose dead writes are dead like any other.

One entry carries an obligation, stated where it is made: `GPR_RETURN_REG2` and
`XMM1` are deliberately *not* in the live-out set, because `lower_terminator`
never writes them -- a `Ret` puts its value in `RAX` or `XMM0`. A lowering that
starts returning a pair has to add them back. Keeping them cost real deletions,
`RDX` being where a scaled index lands.

```
lit    24 rows  insts -1.9%  bytes -1.6%  copies -6.4%
live    6 rows  insts -1.9%  bytes -1.9%
fuzz   23 rows  insts -0.8%  bytes -0.8%  copies -3.4%
bench   unchanged
```

**Not one row regressed, and cycles did not move**: `x2.212` and `x2.214`
against `x2.207` and `x2.206`, which is the run-to-run band. The instructions
removed are real and sit in loop bodies, so this is the mirror of the layout
entry -- there the instruction count was blind to an 8% win, here it reports one
that the clock does not. **Both readings are the same lesson**: neither metric
substitutes for the other, and a change is worth landing on either only when it
regresses nothing on the other.

Six unit tests pin the exit rule, one per case, because being wrong there
deletes live code rather than keeping dead code.

### ~~The layout trace ranked a loop's exit above its body~~

**`cfg::block_loop_depths` called an edge a back edge when it pointed at a lower
block index**, and block indices are not in loop order -- `licm::insert_preheader`
appends preheaders past the end of `func.blocks`. So a loop body could score
depth 0, `block_layout_order` would follow the loop's *exit* instead, and the
header's conditional went back on the taken side: the exact defect the layout
entry above exists to have closed, still reachable on any nested loop.

It is now the dominator-tree answer -- a back edge is an edge whose target
dominates its source, a loop is that target plus everything reaching the source
without leaving it, and two latches under one header are one loop, so the bodies
are unioned per header before they are counted. `detect_back_edges` and
`collect_loop_body` moved from `licm` into `cfg` for it, which is where every
derivation of the CFG's edges belongs; `licm::detect_loops` now shares them
rather than owning them.

```
cycles vs gcc -O2     x2.186 / x2.190  ->  x2.105   (-3.7%)
cycles vs clang -O2   x2.800           ->  x2.698 / x2.700   (-3.6%)
insts   -0.1%   bytes +0.1%   (over the rows that changed, all four corpora)
compile time  +0.7% on a 662-line generated program, 0.0% on a 530-line one
```

**Three passes read this depth and only one of them wanted it exact**, which the
measurement had to separate. `phi_removal` and `compute_loop_depths` weight a
spill by `2^depth`, which asks how often a block runs; the layout asks which
successor *is* in the loop. Handing all three the exact answer scored `x2.108`
against layout-alone's `x2.105` -- nothing -- and re-ranked the splitter's
victims enough to cost `pressure` seeds 20 and 241 their compile, on an XMM
overshoot at a phi seam that no spill can relieve. So the estimate stays where
it is priced in, under its own name (`cfg::spill_weight_depths`), and the exact
depth is the layout's alone. `-O0` output still moves: layout is not gated on
the optimization level.

**It was found by rotating loops, not by looking for it.** Rotation left a
backward `jmp` in a nested loop that no rule of the pass explained, and the
explanation was that the header had been laid the wrong way round all along.

### ~~Loop rotation~~

**135 of 135 back edges in `live` closed on an unconditional `jmp`**, and 130
of the 135 carried no phi copy, so the header's test could be copied onto the
back edge and inverted. `compile::rotate` does that on the emitted item lists,
after register allocation: the instructions are already physical, so nothing in
the e-graph or the block parameters is touched, and the copy is placed on the
edge that would have reached the header -- it runs at the same point in the
trace on the same registers, and the path that runs the copy does not also run
the original. What makes a run ineligible is that it cannot be *written* twice:
a bound label would be bound twice, and a memory or symbol operand is not known
to encode the same at a second address.

**The premise this entry used to carry was wrong, and the correction is the
interesting part.** It said rotation removes the second taken branch of a pair.
It does not: both shapes execute exactly *one* taken branch per iteration, since
the top-test shape's pair is one *not-taken* conditional plus one taken `jmp`.
What goes away is an instruction and a not-taken branch, so the win exists only
where the front end is what the loop is bound by.

Measured in isolation before it was written -- hand-written asm, identical
bodies, only the loop shape differing, min-of-11 interleaved A/B on Zen 3:

```
ALU throughput   4/5/7/11 insns   -0.06%  +0.03%  -0.45%  -0.74%
serial chain     4..19 insns      0.00% +-0.1%   (reproduces to 0.02%)
byte-copy body   8 insns          -4.3%   (holds across six loop-start alignments)
byte-copy body   13/23/43 insns   +0.15%  -1.00%  -0.01%
```

So it is worth nothing on an ALU- or latency-bound loop and `-4.3%` on a tight
memory-shaped one, which is the shape `live`'s hottest kernels have and 26 of
its 135 loops are small enough to be. End to end, back to back under one load
and twice over:

```
cycles vs gcc -O2     x2.205 / x2.200  ->  x2.191 / x2.186   (-0.6%)
cycles vs clang -O2   x2.818 / x2.815  ->  x2.798 / x2.803   (-0.6%)
insts   lit +6.0%   bench +2.6%   live +1.4%   fuzz +1.0%
```

**The instruction column is up and that is the shape of the change, not a
regression.** The test is duplicated once per loop and removed once per
*iteration*, which no static count can see -- the same reason the block-layout
entry above reads flat on instructions while moving cycles 8%.

**A backward `jmp` in the emitted stream is now a loop exit, not a loop.** The
alignment pass is told which header each rotation replaced, since a rotated
header runs once as a guard and padding it pads a block outside the loop.

### ~~Loop bodies were laid out where dominance put them~~

**RPO is a dominance order and says nothing about what should follow a block in
memory.** Its DFS finishes a branch's second successor first, so the reversal
puts the first successor last: for a loop header `branch cond body exit`,
everything reachable from `exit` landed *between* the header and the body. The
header's conditional was a taken forward branch and the back edge a taken
backward jump -- **two taken branches an iteration**, and most cores retire at
most one per cycle, so a five-instruction body was branch-bound at two cycles no
matter what was in it.

**Measured before it was believed: 0 of 113 loops in `live` were rotated**, and
the body sat a median 175 bytes from its header, 37 of them over 256.

`cfg::block_layout_order` is a greedy trace that follows the deepest unvisited
successor, so the body is laid directly after its header, and
`lower_terminator` inverts the condition when both edges are copy-free and the
true side is the fallthrough. The header's conditional is then the one that
*leaves* the loop. Span fell to a median 84 bytes and `byte_copy`'s copy loop
became 12 contiguous instructions with one taken branch, from an 887-byte round
trip with two.

**It is emission order only.** Everything before phase 7 still reads the RPO --
dominance, linearization, the splitter, the allocator -- and phase 7 needed no
RPO at all: every per-block structure is keyed by block index, and the only
thing a position means there is which block a fallthrough reaches.

**It also had to fix how a loop header is recognized.** `emit::loop_header_labels`
read them off backward jumps in the *emitted stream*, which under trace layout
calls a diamond's join a loop -- the second arm jumps back to it. `asm_diamond_branch`
was being padded 7 bytes for a loop that does not exist. `cfg::loop_header_blocks`
asks the CFG instead: a block heads a loop when it dominates one of its own
predecessors.

```
cycles vs gcc -O2    x2.395  ->  x2.207 / x2.206   (-7.9%, two samples)
cycles vs clang -O2  x3.063  ->  x2.813 / x2.810
instructions         lit +0.1%   bench -0.1%   live -0.0%   fuzz +0.1%
bytes                lit +0.4%   bench -0.1%   live -0.8%   fuzz +0.5%
```

**The instruction count is the wrong instrument for this and says so.** It is
flat while cycles move 8%, because what changed is which branches are taken, and
the bytes that did appear are alignment padding now landing on headers that are
genuinely headers. A change measured only by `run_codesize.sh` would have read
as a small regression.

Eight tests changed and every one was the inverted branch sense or the dropped
false-header pad. **`MAX_SKIP` is owed a re-measurement**: its own entry says a
padding budget is priced against the code it pads, and this moved both the code
and which headers get padded.

### ~~A cost model that can see a constant being materialized~~

**`Iconst` still costs 0.0, and that was never the bug.** Whether a constant is
free is the *consumer's* question -- an immediate field costs nothing, a
register operand costs `mov r, imm32` -- so the charge belongs at the parent.
`CostModel::operand_needs_register` already did this for addressing modes; it
now answers true for **every** machine op.

**The generalization is a fact about the representation, not a list.** An
immediate in this e-graph rides on the *op* -- `X86AddI(i32)`, `X86ShlImm(u8)`,
`X86CmpI { imm }`, `X86Lea4 { disp }` -- so an operand still present as a child
class is one the encoding will read from a register. Every other `PureOp` is
priced `INFINITY` and never extracted, so `Op::Mach(_) | PureOp::Addr` is the
whole predicate.

**The `imm32` ALU form now wins on its own**, which was the item's first
consequence and had been priced to lose. `argc & 123456` is `and edx,0x1e240`
where it was `mov edx,0x1e240; and edx,eax`; `tests/lit/asm/alu_imm32.c` pins
it. Nothing had to be re-checked in
`tests/lit/control/main_falls_off_end.c` -- pricing the form to win directly is
what broke that, and charging the register form instead does not.

```
lit    O1   36 rows  insts -1.9%  spills  -0.7%  reloads  -0.8%  copies -3.1%
fuzz   O1   86 rows  insts -2.2%  spills  -2.1%  reloads  -2.8%  copies -2.2%
bench  O1   10 rows  insts -2.7%  spills -15.4%  reloads -25.5%
live   O1   24 rows  insts -7.3%  spills -17.9%  reloads -14.2%
```

**Cycles `x2.459` to `x2.377` against `gcc -O2`**, twice, which is the first
change in a while to move them past run-to-run variance -- and `live` is where
the instruction count moved most, so for once the two agree. Both levels move:
extraction runs at `-O0` too, and pricing an instruction correctly is not an
optimization a level buys.

Two of 1004 rows got *more* instructions (`bench/matmul.c` at `-O0`, 393 to
400; `fuzz/mixed-seed14` at `-O1`, 370 to 372).

**The exact charge was tried and loses.** The same constant is charged once
per parent, where a shared one is materialized once. Extracting twice, the
second time splitting each constant's `mov` across the parents the first
extraction chose to read it from a register, moves 7 of 1040 rows and none
of the 78 `bench` and `live` rows; all 7 get worse:

```
O0   5 rows  insts +0.45%  spills +0.59%  reloads +0.55%
O1   2 rows  insts +0.72%  copies +6.41%
cycles  geomean +0.06% (no kernel's code changed; noise)
```

The mechanism is that a constant shared from one register is a value live
from its `mov` to its last reader, where the immediate or a remat costs no
register at all. The overcharge is a crude price for that live range, which
the exact count removes without replacing. Pricing the live range directly is
the register-pressure term in extraction, not a use count.

**A second overcharge is deliberate and was measured out.** The immediate ALU
forms price `size` as their true encoding *less the register form's* `3.0`,
which double-counts against the `mov` now charged to the register form. Pricing
them honestly moves 11 of 1004 rows -- `-0.6%` instructions on `lit`, `-2.6%`
on `bench`, `-1.5%` on `live`, `+0.1%` on `fuzz` -- and costs `bts r, imm8` to
`or r, imm32`, correctly: Skylake's reciprocal throughput is 0.25 against 0.5,
and `Balanced` weights `size` at 0.1. Giving up an x86-64 form for a generic
one to gain nothing is the wrong trade, so the relative pricing stays and
`tests/lit/asm/bit_ops.c` is what says so.

### ~~SCCP~~

**A parameter every predecessor passes the same constant to *is* that
constant**, and `compile::sccp` now removes it: unions its class with an
`Iconst` it mints, drops the position from the block, from the `BlockParam`
nodes and from every incoming edge, and iterates to a fixpoint because a removed
parameter is a constant its own block may pass on.

**The merge form miscompiles, and that is why the pass removes.** Merging the
parameter's class with the constant's leaves a class holding *both*
`BlockParam(b, i)` and `Iconst(k)`, and `cfg::resolve_block_param_vreg` asks the
target block's own `BlockParam` first -- so a use reads the parameter's
register, whose phi copy on the edge sources that same merged class and copies
the register from itself. Removing the parameter leaves the class holding the
constant alone, so nothing has a second answer to prefer. It also retires the
single-predecessor merge that had the same latent hazard.

**It needs no acceptance test of its own**, unlike `phi_removal`: the class it
unions into is always a constant, which every block can re-emit, so the
barrier-result hazard that test exists for cannot arise. It also runs before
extraction, so there are no schedules to invalidate.

**The conditional half is not done**, and is the one thing left in this item: an
edge a constant branch can never take still contributes its argument to the
meet, so a parameter two arms disagree about survives even when one arm is
unreachable. `dce`'s constant branch folding does remove those blocks, but it
runs after extraction and so cannot feed this. Unmeasured -- count how often an
argument comes from a block a folded branch will delete before writing it.

**It runs before saturation, and that is where the payoff is.** Removing the
parameter buys the copies; folding through it buys the rest, and after
saturation there is nothing left to fold. `x * 3 + 1` behind a parameter both
arms pass `7` becomes `mov esi, 22`, four instructions to one.

**It is `-O1` only**, for the reason the dead-load half of DCE is: a parameter
carrying a merged constant is a source variable at the merge, and removing it
takes away the storage a debugger reads it from. That also keeps it inside what
`run_diff.sh`'s `-O0`-vs-`-O1` leg can see; a transform running at both levels
is visible only to the `cc` oracle, which is the same argument the two
allocators rest on.

**Measured, and several times the entry's own prediction** -- which read `lit`
`-5.2%` over 33 rows and `fuzz` `-1.3%` over 88, for the meet alone. Every
`-O0` row is byte-identical, so these are the `-O1` rows that moved:

```
lit     insts -19.4%  bytes -21.8%  spills -31.2%  reloads -28.9%  copies  -7.6%   42 rows
fuzz    insts -12.3%  bytes -14.9%  spills -20.8%  reloads -18.4%  copies  -4.1%   89 rows
bench   insts  -2.0%  bytes  -1.8%  spills  +0.0%  reloads -26.9%  copies  +2.6%    8 rows
live    insts  -2.7%  bytes  -3.5%  spills  +0.0%  reloads -31.2%  copies +14.9%    5 rows
```

`bench` and `live` move least, by construction: their kernels seed from `argc`
so no parameter is provably constant, and what they gain is the reloads -- 24 of
them for 8 copies, on absolute counts small enough (55 to 65) that the
percentage overstates it. **Cycles do not move**: `x2.459` and `x2.482` against
`gcc -O2` over two samples, against `x2.489` before, which is run-to-run
variance. Same lesson the instruction count keeps teaching -- the work removed
is real and is not on the `live` kernels' hot paths.

Four lit tests changed because the constant folded *past* what they checked:
`ir/const_fold.c` folds `fold() - 7` to `0` where it used to stop at
`iconst(7)`, and both `inline/` tests fold their whole `main` to `xor eax,eax;
ret`.

### ~~Dominance-scoped elaboration~~

**The premise was wrong, which is why it cost a placement rule rather than a
rewrite.**

The item read: "the e-graph does local CSE only, so repeated address
computations and field loads survive across blocks -- typically 5-15% on
real code", and proposed Cranelift's answer, rebuilding SSA in
dominator-tree order. **But blitz's e-graph is function-wide.** The same
expression in two blocks is already *one class*; cross-block CSE is not
missing and never was. What was missing is only *placement*: which block
emits the class. Checked on a diamond whose arms both compute
`argc * 7 + 3` -- one class, emitted twice, because linearization emits in
the first block to name a class and neither arm dominates the other.

**The fix is one pre-pass**, `linearize::class_placement`: emit each class
in the nearest common dominator of the blocks that need it, closing over
the extraction's children so an operand is always in scope where its
consumer lands. The precedent was already in the file, applied to one op --
entry parameters are emitted at the entry block because "a param that two
sibling branches both read gets re-emitted in each". This is that rule for
every class.

**Unrestricted it loses, and the number is the point**: `+6.5%` spills,
`+10.1%` reloads, `+1.7%` instructions, `+13.8%` cycles. Computing once
and holding the value from the dominator to the last use is a *trade*
against re-emitting into short ranges, and the allocator pays for it. So
placement is taken only where the subtree costs more than the one spill
store and reload it risks -- the splitter's `SLOT_STORE_LOAD_COST` of 5.0,
already the price of exactly that pair.

Gated: **instructions `-5.3%`, spills `-3.6%`, reloads `-4.3%`, copies
`-11.2%`, and not one of the 124 changed rows got worse.** Cycles
unchanged at `x2.49` over two samples -- the work removed is real and is
not on the `live` kernels' hot paths, which is the same lesson the
instruction count keeps teaching.

The Cranelift rewrite is still available and would additionally delete the
per-block re-emission machinery and shrink the "one class maps to several
VRegs" hazard. It is no longer justified by GVN, because there is no GVN
here to win.

### ~~Tail call optimization~~

A tail self-call is now a `jmp` to the label bound *after* the prologue:
arguments into their ABI registers exactly as a call needs them, and control
to the top of the body. The frame is neither torn down nor rebuilt, RSP does
not move, and the body begins by moving each parameter out of its argument
register -- which is the state a fresh entry would be in. No `call` means no
return address pushed, so the base case's `ret` returns to the original
caller.

`tests/lit/live/tail_recursion.c` exists to price it, because nothing could:
`bench`, `live` and the generated programs contained **zero** tail-call sites
between them, and the 59 in `lit` are almost all `main` returning a call
once. Median of 5 at `ARGS=100`:

```
blitz -O1, no TCO        146.6M cycles    x2.87 vs gcc
blitz -O1, self only     107.8M           x2.11            -26.5%
blitz -O1, self + other   72.5M           x1.42            -50.6%
gcc -O2                   51.1M
clang -O2                 16.4M
```

**Both forms, and they differ in one thing that decides everything else:
whether the frame this function built is the one the callee will run in.** A
self-call jumps to the label bound after the prologue and the frame stands.
A call to another function tears the frame down first -- the callee's
prologue builds its own -- so it is `setup_call_args`, then
`abi::emit_frame_teardown`, then `jmp <symbol>` as a new
`MachInst::TailCallDirect` (`E9 + rel32`, the same PLT32 relocation a call
uses). RSP is then back on the return address the original `call` pushed, so
the callee returns straight past this function. The argument registers
survive the teardown because they are caller-saved and the teardown only pops
callee-saved ones.

`emit_frame_teardown` is the epilogue *without* the `ret`, split out of
`emit_epilogue` rather than duplicated: the two have to move RSP by the same
amount or the callee reads its return address from the wrong place, and
nothing downstream could see that. Getting it wrong the first way was
visible immediately -- the epilogue emitted its `ret` before the jump, so the
function returned instead of tail-calling and the kernel printed 140106
instead of 264767.

**A static count cannot see most of this**, which makes it the sharpest
example in the repo of why the ranking is cycles: a `call` becomes one
`jmp`, so the self-call form moved `-0.8%` instructions for `-26.5%` cycles.
The win is that a recursion deeper than the return-address predictor makes
every `ret` mispredict, and this removes the pair.

29 `lit` rows do improve on instructions, at `-3.7%` to `-16.7%` -- every
`return f(x)` in the corpus loses its call and its `ret`. `bench` and the
generated programs do not move at all; they discard no call results and
return no call directly.

`BLITZ_PASSES=-tail-calls` turns it off; it is on at `-O1` and off at `-O0`,
where the recursion's frames are what a debugger walks.
`lit/functions/tail_self_call.c` pins it, with `n * f(n - 1)` as the control
that must keep its call.

### ~~Loop headers were aligned by accident~~

**It was worth up to 20%.**
`emit::align_loop_headers` was written, exported from `emit/mod.rs`, and
**never called**; `enable_nop_alignment` was `false` at both levels and was
never read. So where a hot loop fell relative to a fetch boundary was
whatever the instruction stream happened to produce.

**Landed, `-O1` only, `BLITZ_PASSES=-loop-align` to turn it off.** Over the
24 `live` kernels, `x2.852` cycles against `gcc -O2` became `x2.797`:
**`-1.9%`**, and repeat runs put it at `-2.3%` (`2.852/2.849` off against
`2.797/2.773` on, so the off side reproduces to `0.1%`). `.text` grows
`+0.46%` and instructions `+0.51%` over the 167 rows that changed.

**It is not a monotone win and the spread is the finding.** `matmul_rt`
`-20.2%` -- which is the `+20.7%` layout artifact below, reclaimed -- then
`call_hot` `-8.7%`, `state_machine` `-5.4%`, `int_divide` `-4.8%`,
`accum_pair` `-4.1%`, `hash_mix` `-3.8%`. Against `mixed_width` `+4.7%`,
`transpose` `+2.8%`, `float_convert` `+2.0%`, `byte_copy` `+1.7%`.
Alignment is a coin flip on any one loop; what it buys is that the flip is
now a property of the loop.

**The cap was measured twice and the answer inverted, which is the part
worth keeping.** Against the code as it stood, `MAX_SKIP = 8` aligned 54%
of the 184 `bench`+`live` headers -- exactly the 9-in-16 the policy allows,
so nothing was lost to relaxation moving a header after it was padded --
and measured `x2.797` where no cap aligned 99% and measured `x2.819`. The
cap won, on half the bytes. **After optimistic coalescing took 28% of the
copies out, it loses**: `x2.725` capped against `x2.685` uncapped, two
samples each. `MAX_SKIP` is now 15, so every header is aligned.

A padding budget is priced against the code it pads, and `-7%`
instructions was enough to move where the trade lands. Do not carry this
constant through a change that moves code size; re-measure it.

**A loop header is a label a backward jump targets**, computed from the
emitted stream, and that is superseded: `emit::loop_header_labels` is gone
and `cfg::loop_header_blocks` answers it from the dominator tree, since a
backward jump names a join under trace layout and a loop's *exit* under
rotation. The pass is told which headers a rotation replaced, because a
rotated header runs once as a guard.

**Two things it had to get right.** The offset is measured from the
function's first byte, so it includes the prologue -- which is encoded
separately from the instruction stream, and which the pass as written did
not count. And padding and relaxation each move the other, so
`align::loop_header_pads` iterates them; correctness does not rest on that
converging, because relaxation runs last on the padded stream and only ever
*widens* a jump, so no jump can be left short and out of range. Which side
of the label the NOPs land on is the other half: padding after the binding
point puts them inside the loop, where every iteration pays.

**Function starts are aligned now, which is the half of this that had no
hazard.** `compile_module_with_globals` pads to 16 between functions, and
what that buys is not speed -- `+0.04%` geometric mean over 24 `live`
kernels, which is nothing -- but *invariance*: a function's offsets modulo 16
no longer depend on the length of anything before it, so a codegen change in
one function cannot re-time the loops of another. Demonstrated rather than
argued: growing the first of four functions used to shift every absolute
address in the last one modulo 16 (`14 15 0 2 4 ...` became `9 10 11 13
15 ...`) and now leaves them identical. `compile::module`'s
`function_starts_are_16_byte_aligned` pins it.

**What is left is the loop headers, and the ordering is the problem.** NOPs
have to go in before branch relaxation, or a jump the relaxer shortened may
no longer reach; but relaxation then shrinks jumps and moves the header it
just aligned. It needs align and relax iterated to a fixpoint, which is what
an assembler does and what this pass does not. Two other things it gets
wrong as written: the offset it computes is relative to the *body*, while the
prologue is encoded separately and is part of the distance, and it never asks
whether a loop is hot enough to be worth the padding.

**Measured, and the measurement is the point.** Removing 4 dead `lea`s from
`live/matmul_rt.c` -- a strict reduction, `-107M` dynamic instructions --
cost `+94M` cycles, `+20.7%`. Not the frontend (idle went 0.29% to 0.67%, a
rounding error against 20%), not branches (218.3M and 0.10% missed in both),
and IPC fell 5.99 to 4.77. Then adding three unrelated instructions before
the loop, changing nothing but where the code sits, took the same comparison
from `x1.2069` to `x0.9901`.

**This puts a layout term in every number the perf harness prints**, and
nobody controls it. Two consequences: a pass that changes code size can be
credited or blamed for up to 20% that has nothing to do with it, and
`run_perf.sh` results are not comparable across changes that move code. Wire
the pass up, then re-measure anything the layout could have decided.

### ~~Dead instructions in the final stream~~

`emit::dead_inst` deletes
instructions that compute a value nothing reads, over backward register
liveness on the CFG `verify` already recovers from labels and branches.

**Why it has to be here.** Lowering folds an address into the addressing
mode of the load that uses it and decides that per consumer, at the last
possible moment; when every consumer folds, the `lea` is left with nothing
reading it. No earlier pass can see that -- DCE runs on the CFG before
scheduling and the e-graph never sees an effectful op. Measured before the
pass: 122 of 7801 instructions over `bench` and `live` were a `lea`
immediately followed by an instruction naming the same address in its own
mode, in every one of the 34 kernels, and they sit in loop bodies.

```
bench   insts -2.69%   copies -1.80%    over 14 changed rows
live    insts -1.33%   copies -2.67%    over 19
fuzz    insts -0.40%   copies -1.13%    over 54
lit     insts -0.98%   copies -1.35%    over 44
```

**Zero regressed rows in any of the four corpora.** Cycles over `live`:
`-0.85%` geometric mean, or `-1.69%` excluding `matmul_rt`, whose `+20.7%`
is the layout artifact the loop-alignment entry above is about. Six kernels
gain more than
1%: `histogram` `-11.8%`, `nested_carried` `-9.1%`, `pointer_chase` `-5.4%`,
`branchy_filter` `-4.4%`, `byte_copy` `-3.7%`, `state_machine` `-1.9%`.

What it will delete is deliberately short: register-to-register moves,
immediate loads and `lea`, and nothing else. Not arithmetic, because EFLAGS
is not a register this liveness models; not anything touching memory; not a
write to RSP or RBP. `BLITZ_PASSES=-dead-insts` turns it off.

**The bug worth remembering**: `MachInst::CallDirect` carries a symbol and no
operands, so `uses()` says a call reads nothing -- and the `mov`s putting
arguments in their ABI registers were dead. That deleted the argument setup
of every call in the corpus, 248 of 576 lit tests, and is why `call_reads`
exists.

### ~~Dead call elimination~~

For provably pure functions.
`dce::pure_functions` is the greatest fixpoint over the module -- a function
is pure when it stores nothing and calls nothing impure, so a self-recursive
one stays pure and every extern is impure because nothing here can see into
it. `eliminate_dead_pure_calls` then removes a call whose results no e-node
and no other effectful op reads. Both halves of that are needed: the e-graph
holds the pure computations and the CFG holds the effectful ones.

**It removes the one dead computation nothing else could.** An effectful op
is invisible to the e-graph by construction, so a call the inliner declined
and whose result went unread survived every pass. Measured: 3 `fuzz` rows
at `-3.1%`, `-5.2%` and `-4.0%` instructions with copies down with them,
`bench` and `live` untouched -- those corpora discard no call results.
Gated with the dead-load half, and for the same reason: removing a call
takes away something a debugger could step into, which is the line `-O0`
holds. `lit/functions/dead_pure_call.c`.

It found a stale test on the way: `zero_arg_void_mixed.c`'s `void nop()
{ return; }` is pure, its result list is empty, and all nine calls to it
were removed -- correctly, and leaving the test asserting nothing about the
call-point detection it was written for. Its callee now stores.

### ~~Inner-loop parameters that only forward the outer loop's~~

**tinyc makes every live variable a parameter of every loop header**, so an
inner loop's header takes the outer loop's values and passes them straight
back on its own back edge. `phi_removal` refused to remove one whenever its
source was itself a `BlockParam`, `Param`, `LoadResult` or `CallResult`, even
where the source's emitter dominates and nothing has to be re-emitted -- which
is every such forwarding parameter. `sort_search` removed 1 parameter in the
function; its binary-search loop copied 13 spilled values slot to slot through
`rax` on every back edge. With the dominance case allowed it removes 48.

**Removing the edge argument also removed what placed the source.** The
re-linearization then emitted the source at its remaining users, inside the
inner loop: `float_convert` recomputed `((argc + r) * 5) & 7` every iteration
(+22% instructions). `Removal::pins` keeps each source in the block that
emitted it. That shape predates this change; the veto only kept it rare.

```
cycles  geomean -10.60%  17 faster, 7 slower of 24 (compare_perf, vs before)
O1      spills -23.0%  reloads -15.6%  copies -9.5%  insts -5.3%  (changed rows)
O0      spills -23.2%  reloads -20.0%  insts -16.4%
```

The two follow-ups it exposed are committed with it: a call now names the
argument registers it reads (`MachInst::CallDirect::reads`), where
`dead_inst` assumed all six, which kept every address computed before a
`printf` live; and a cross-block split victim that is a constant or a stack or
global address is re-emitted at each use instead of stored to a slot
(`split::cross_block_remat_op`). Together, against the binary before the
session: `x2.10 -> x1.86` against `gcc -O2`.

### ~~A folded address took a register~~

A Load or Store address that extracts to `Addr` was a VReg of its own, the
barrier's address role, with base and index appended to keep them live; the
access folded `[base + index*scale + disp]` only opportunistically. Every
access cost the splitter and both allocators one register nothing reads, two
with a `StackAddr` base. In `branchy_filter` that alone spilled the loop index.

Linearization now commits such an address as `EffOperand::Folded`: the block
emits base and index, the barrier's roles are those components, and lowering
builds the memory operand from them. Only an address this block computes and
nothing else in it names is folded; one available from a dominating block stays
a register, since folding it keeps two values live across the gap instead of one.

```
cycles  geomean -8.02%  21 faster, 3 slower of 24 (vs the binary before)
O1      spills -46.8%  reloads -43.9%  insts -18.2%  copies +11.2%
```

The new pressure picture reached three allocator defects that predate it, each
now in `tests/fuzz/corpus/fixed/`: the splitter could pick a division's pair as
a victim (`args-seed126`), stack-argument routing replaced a register-position
argument that coalescing had merged with a stack one (`args-seed26`), and the
dead-difference `cmp` downgrade missed a split pair's store as a reader
(`mixed-seed151`).

## Current state (2026-12-19)

- 1040 Rust tests + 604 lit tests, all green. `cargo fmt` clean, `cargo clippy
  --all-targets` clean, zero build warnings, zero rustdoc warnings.
- `BLITZ_VERIFY=1` and `BLITZ_VERIFY=strict` green across both suites, with no
  row red on purpose. **No `P0` item is in the Start here queue any more**: the
  queue starts at `P1`. `P0` still holds the items below that no reproducer names
  -- the `assign_args` panic, the C-surface probe, the second implementation, the
  one-fact-one-place audit.
- `bash tests/lit/run_diff.sh`: 362 compared `-O0`-vs-`-O1` and against a
  reference compiler; no skips, no differences under gcc or clang.
- **`-O0` is on `regalloc::fast` and both levels are correct.** Everything below
  is `-O1` unless it says otherwise.
- `bash tests/fuzz/run_corpus.sh`: 22 `fixed` programs, all passing at both
  levels, and nothing open.
- Generated programs: `mixed` 400/400, `args` 400/400, `pressure` 400/400, which
  is what `run_fuzz.sh` now sweeps by default, plus `abi` -- 152 programs
  enumerating the argument surface rather than sampling it, all passing. **The width is what makes it a
  check** -- the `-O1` allocator bug in `fixed/args-seed310.c` is at seed 310 of
  `args` alone, and at the 30 seeds the gates used to be run at, all three
  shapes were green while seven programs miscompiled.
- Code quality has a baseline: `bash tests/run_codesize.sh --check`, over `lit`,
  `bench`, `live` and `fuzz`, fed by `BLITZ_DEBUG=stats`.
- Code quality also has an *absolute* number, which is the one the Goal is
  written against: `bash tests/run_perf.sh`, `x2.10` cycles vs `gcc -O2` and
  `x2.68` vs `clang -O2` over the 24 `live` kernels, median of 5 `perf stat`
  samples each. Cycle counts vary
  ~1% run to run here; instructions retired vary 0.00%, and are the wrong metric
  for the reason the Goal gives. Widening `live` has no natural ceiling and is
  always a valid use of leftover time.
- **Loop headers are aligned**, so a loop's distance from a fetch boundary is a
  property of the loop and not of everything emitted before it. Together with
  16-byte function starts that closes the layout term the perf numbers used to
  carry; it does not make the numbers noise-free, since a change that moves code
  *within* a function still moves its unpadded headers.
- `--gap` still prints the static instruction and byte ratios and is still
  worth reading -- it is how a folded program is *detected*, since `lit` and
  `fuzz` compute a fixed answer from no runtime input and `gcc -O2` emits the
  constant. It is a diagnostic. It is not the ranking, and it read `x1.29` where
  the truth was `x3.07`.
- **Compile time is superlinear in blocks x classes**: `secs ~ (B*C)^0.86`,
  R2=0.92, and **both levels sit on one line**. `-O1` is not intrinsically
  cheaper, it hands the same pipeline a smaller IR. **How far that cancels out
  is the program's, not a property**: on a 6048-line input the two levels came
  out at 246ms (`-O0`) and 250ms (`-O1`), where on the largest `gen_c.py` will
  produce today -- 3193 lines, `mixed` seed 28 -- they are 89ms and 225ms. Do
  not quote "both levels sit on one line" as a general claim; the line is
  `secs ~ (B*C)^0.86`, and the levels sit on it at different `B*C`. The remaining Theta(B*C) site
  is the splitter's pressure scan; linearize's per-block class-map
  evict-and-restore has been narrowed. `bash tests/profile.sh <src> [flags]` is
  the way in; `perf report` hangs on these profiles, `perf script` does not.
- Pipeline: IR -> inlining -> DCE1 -> store/load forwarding -> DSE -> LICM ->
  e-graph rewrite (rebuilt children first, every rule on each node as it is
  created) -> cost-based extraction -> DCE2 -> linearize -> trivial
  block-parameter removal (re-extract + linearize again) -> DAG schedule ->
  live-range splitter (`-O1`, and only where the colouring fails) -> regalloc
  (`-O1` function-scope Chaitin-Briggs, `-O0` every value in a frame slot) ->
  terminator lowering -> MachInst lowering -> branch relaxation -> ELF.
- **What the e-graph is actually doing**, since the pipeline line above makes it
  look like the optimizer: it is the *instruction selector*, which is where
  competing forms genuinely exist and a cost model has to choose between them,
  plus a cleanup rewriter. Iterating to a fixpoint was worth 0.39% and is gone:
  each node is rewritten once, at creation, with its children final, which is
  cycle-neutral against it (`+0.27%`, noise). See Decisions, and the
  exploration-rule experiment in P1 for the one way more rewriting could pay.
- Implemented e-graph rules: see `docs/internal/egraph-optimization-roadmap.md`.
- Splitter design: see `docs/internal/split-pass-plan.md`.

## Priorities

### P0 -- Correctness

A fast wrong answer is worthless, and an optimizer this size certainly has
subtle bugs left. Every miscompile of the last several months was found by the
generated corpus and its two oracles, not by a hand-written test happening to
hit the right shape -- which is the argument for keeping the generator ahead of
the compiler rather than treating a green suite as evidence. The priors on where
bugs live: **regalloc** (splitting, coalescing, spill/remat, cross-block
liveness) first by a wide margin, then the **memory passes** (forwarding/DSE
resting on a conservative alias model), then **isel width and type handling**.

**What exists**, all green and described in `CLAUDE.md`: the `-O0`-vs-`-O1`
differential with a `cc` oracle beside it (`run_diff.sh`), the UB-free generator
and its shrinker (`gen_c.py`, `reduce.py`), the per-pass IR verifier and its
strict mode (`BLITZ_VERIFY`), and the machine-level verifier over the final
instruction stream. The gate set is **fixed at four runs**; new invariants go
inside the runs that already happen. A battery that grows every time something
is learned stops being run between every change, and one-change-at-a-time is
what makes attribution possible here.

**Open correctness work, before any diagnostic.**

- [x] **An odd number of stack arguments misaligned the stack.** SysV wants
      `RSP % 16 == 0` at a `call` and `setup_call_args` emits one `push` per
      stack argument, so seven integer arguments left the callee eight out and
      its own call into libc faulted. Even counts survived by luck, which is why
      nothing caught it: the generator's `args` shape and every corpus program
      land on even counts. `abi::stack_arg_bytes` now owns the number the setup
      and the cleanup both move RSP by, padding an odd count. Costs one `sub` per
      such call site -- 50 rows of `lit` and `fuzz` at +0.0% to +0.4%, with
      `bench` and `live` unmoved. `corpus/fixed/stack_arg_alignment.c` and
      `lit/functions/stack_arg_alignment_odd.c`.
- [x] **Entry parameter moves were a sequence, not a parallel copy.** A
      parameter in a caller-saved register gets no pre-coloring when its block
      contains a call (`precolor::assign_param_vregs_from_map`), so it arrives by
      an entry move instead -- and the two lists of those moves were emitted in
      order, letting `mov rcx, rdi` destroy the fourth argument before the move
      that reads it. Six arguments summed to `a+b+c+a+c+f`. The same shape at
      `-O0` gave every parameter the first free register, since `pick` starts
      from an empty `taken` at each instruction, and stored one value into all
      six slots. Both are now the one fact they always were: a parameter is in
      its argument register before the function's first instruction runs.
      `lit/regalloc/entry_param_parallel_copy.c`. **Found by reading the values
      out of a program the segfault above was hiding** -- 546 lit tests, 335
      differential comparisons and 400 seeds a shape were all green while a
      six-argument function that calls anything computed the wrong sum.
- [x] **Every parameter of a function was modelled as holding a register at
      entry.** True of a block parameter, whose phi copies wrote it on the edge,
      and of a register-passed function parameter, whose caller did. False of a
      stack-passed one: its value is in the caller's frame and its marker *is* the
      load. `add_param_interferences` and the splitter's two pressure scans both
      asserted it of all of them, so 15 integer parameters were a clique of 15
      where 14 colours exist and `callee` did not compile at `-O1` -- at a
      measured peak of 8 GPRs live, so the graph and the pressure disagreed by
      seven. Fourteen fitted exactly and hid it. `abi::marker_is_entry_resident`
      is now the one place that decides, and the splitter and the colourer read
      the same one -- they have to, or the colourer needs a register the splitter
      was never asked to free. `lit/functions/fifteen_int_params.c`. Found by the
      ABI enumeration; changed none of the 980 codesize rows.
- [x] **A non-`static` function with no caller in its own file was not emitted**,
      so separate compilation produced an object nobody could link against. Two
      files, `helper` defined in one and called from the other:

      ```
      /usr/bin/ld: b.o: in function `forward':
      (.text+0x18): undefined reference to `helper'
      ```

      `readelf -sW` on the object showed `main` alone where `cc` emits `main` and
      `helper`. Nothing in that translation unit calls `helper`, so the
      dead-function elimination that `lit/inline/dead_func_eliminated.c` covers
      removed it -- right for a whole program, wrong for a `-c` compile, where any
      external definition may be the one another object needs.

      **The condition it was gated on was `has_main`, and that is a fact about the
      module rather than about the compilation.** `CompileOptions::whole_program`
      is the fact that was missing, it defaults to `false`, and only the driver
      sets it: a module is the whole program when it is the sole input *and* this
      run produces the executable. That covers `-c` and the multi-input link too,
      which fails identically -- `tinyc a.c b.c` compiles each file separately and
      links the objects afterwards, so neither is a whole program either.
      `has_main` is now checked inside `eliminate_dead_functions`, next to the BFS
      that needs a root, rather than derived by two callers.

      **What it costs**: a `static` helper is kept as well, because `ir::Function`
      carries no visibility and nothing can tell the two apart. Recovering that
      needs `static` in tinyc and a linkage field on `Function`. Note also that
      elimination is still reached only through `inline_module`, so it does not run
      at `-O0` at all.

      `lit/multifile/cross_file_uncalled_definition.c` and the tinyc unit test
      `test_uncalled_definition_survives_separate_compilation` pin both halves.
      Found while checking that a cross-object *tail* call links. It has nothing to
      do with tail calls -- the non-tail version failed identically -- and it is the
      kind of defect no single-file corpus can see, which is the same gap the
      multi-file tests exist for and did not cover: every one of them puts `main`
      in the file under test and the helpers in a file that has none, so
      `has_main` was false there and the elimination never ran.
- [ ] **`assign_args` `unreachable!()`s on a struct** (`src/x86/abi.rs`). Same
      tier mistake: the frontend cannot produce one today, so it reads as a
      feature gap, but the failure mode is a panic rather than a diagnostic.
- [ ] **Probe the C surface the way the ABI surface should be probed.** Twenty
      small programs run against `cc` found five failures, and the four that
      were silent wrong answers were worth more than the whole session's
      guessing: block scoping, pointer difference, an unsigned compare whose
      condition was flipped out from under it, and a logical shift folded on a
      sign-extended pattern. The loud ones -- a missing `sizeof(expr)` -- cost
      nothing, because a parse error cannot be mistaken for a result. **tinyc is
      inside every oracle's trusted base**: `run_diff.sh` compares blitz against
      `cc` on source tinyc parsed, so a frontend bug is reported as a blitz
      difference and costs a session in the wrong component. This is the same
      item as the ABI enumeration above, moved up a level from calling
      conventions to the language.
- [ ] **A second implementation of the pass with the worst bug rate.**
      `regalloc::fast` was built for DWARF and turned out to be the highest-yield
      bug finder in the project: it found an `-O1` allocation bug within hours of
      being correct, and `BLITZ_VERIFY` over it found two more. That is ~350
      lines. The same is available for the scheduler (source order, no DAG) and
      the extractor (greedy, no cost model), and each would make a whole pass's
      bugs a disagreement `run_diff.sh` can see rather than an answer both levels
      give. **Treat this as a standing strategy, not the one-off it looks like.**
- [x] **Enumerate the ABI surface rather than sampling it.** `tests/fuzz/gen_abi.py`
      walks counts 0..25 x {int, double, mixed} x {leaf, calls printf}: 152
      programs, 7.8s, the fourth shape of `run_fuzz.sh` rather than a fifth gate.
      **The ceiling is past the register file on purpose**: the first run stopped
      at 16 and both defects it found were at 14 and 15, at the top of the range,
      which is the signature of a bound hiding something rather than one that has
      been reached. 17 through 25 are clean at both levels and under
      `BLITZ_VERIFY=strict` -- 19 integer arguments on the stack -- so the two
      fixes generalise rather than being off-by-one patches at the sizes that
      exposed them.
      A failing program *names the argument* -- the callee returns the 1-based
      index of the first one that did not arrive. **Three defects on the first
      run**, none of them reachable from `gen_c.py`, which caps at 12 parameters:
      a silently wrong first double at `-O0` from nine parameters up (the entry
      sequence scratched XMM0 while it still held one), a call of 14 arguments
      that could not be allocated at either level, and 15 parameters that could
      not be coloured because every parameter of a function was modelled as
      holding a register at entry. **All three fixed, and 98/98 passes under
      `BLITZ_VERIFY=strict`.** None of the three changed a single one of the 980
      `run_codesize.sh` rows, which is the measure of how far outside the sampled
      space they were.
- [ ] **A "one fact, one place" audit.** Two bugs in one session were the same
      fact derived twice and disagreeing -- the block's `param_vregs` against
      `cfg::resolve_block_param_vreg`, and `Op::BlockParam`'s shadow modelled
      while `Op::Param`'s was not. The repo already knows this pattern:
      `EffOperand` and `TermArgs` were exactly this refactor, and "a block
      resolved an e-class to the wrong VReg" is nine bugs. There is no item for
      finding the instances that are left.

**Diagnostics worth building, each earned by a session it would have shortened.**
None is a gate; they are what turns a wall of numbers into a name. **Kept
deliberately short.** Twelve unbuilt diagnostics is a backlog that never drains,
and neither of the two things that actually found bugs recently -- a second
implementation, and a wider sweep -- was on that list. Build the rest the next
time an absence costs a session.

- [ ] **Make the per-function VReg numbering impossible to miss.** Numbering
      restarts at v0 in every function and the dumps repeat bare `v14` on every
      line, so any analysis over a whole `--emit` run silently pools `v5` in
      `main` with `v5` in `f0`. That manufactured a measured "5 flags values live
      at once" that did not exist and nearly sent a refactor the wrong way. Print
      `f0:v14`, or state the scoping in the header of every block.
- [ ] **A `BLITZ_DEBUG=spill` category.** Spilling is the only major pass with no
      trace of its own: what it chose, whether the choice was slot or remat, and
      what the slot was. Today the choice is inferred from `slots committed=0`
      meaning "it must have rematerialized". Note the trap it has to avoid: read
      the choice off the list the *colouring* ran on, never off the result -- a
      rematerialized VReg's defining instruction is already dropped there, so
      every candidate reads as "no def" and points at a bug that is not there.
- [ ] **Reference IR interpreter.** The stronger oracle: execute the IR
      directly and compare against the compiled binary. Also lets a failure be
      attributed to a specific pass by re-running the interpreter on the IR
      after each stage.
- [ ] **The rest, unranked and not scheduled**: naming the pass behind each
      `--check` regression, a decision diff rather than an output diff,
      callee-saved preservation at machine level, a stronger UB guard in
      `reduce.py`, rewrite-rule equivalence tests, a regalloc stress mode, a
      csmith-lite for tinyc, and every fuzz find landing as a lit test. Each is
      justified; none has been paid for by a session recently enough to rank.

### P0 -- Measurement

Without numbers, "most optimized" is unfalsifiable and every session drifts.

**What exists**: `bash tests/run_codesize.sh [--check|--update|--gap]` over four
corpora with a baseline each in `tests/baselines/`, fed by `BLITZ_DEBUG=stats`.
Instruction count, `.text` bytes, spill stores and reloads per (program, level);
a generated program that does not compile is a `-` row rather than an omission,
so the holes stay visible.

- [x] **Measure how fast the code actually runs.** `bash tests/run_perf.sh`:
      `perf stat` cycles for blitz and each reference on the `live` kernels,
      median of 5, ranked by cycle ratio. This was deferred on the grounds that
      blitz-against-itself had refereed every decision so far -- and that is
      exactly what went wrong, since blitz-against-itself cannot see that its own
      yardstick is 2.4x optimistic.
      **Wall clock was the wrong instrument, not the wrong question**: it reads
      0.9-45% run to run here against cycles' ~1%, because it measures the
      scheduler as much as the code. Counters were free and already installed.
      The kernels each take their repeat count from `argc`, so an ordinary run
      does a hundredth of the work and the lit and differential harnesses stay
      quick.

### P1 -- Optimizer gaps

**Ranked by evidence, and no open entry has any.** Every item below is ranked on
argument, which is the weaker thing and is marked as such per item. The honest
first step for an unmeasured entry is to measure it, not to implement it -- that
is what turned the copies item around, what showed the elaboration item was
resting on a false premise, and what made SCCP three times the win its own entry
predicted.

- [ ] **Loop strength reduction + induction variable recognition.** Written
      (`compile::lsr`), correct, off at every level, and a measured loss. See
      the Start-here entry for the two pieces it is missing and the closed entry
      for its numbers.

      **The 2-5x this used to claim is the literature's, on other compilers, and
      it does not transfer.** `base + i*scale` is an addressing mode on x86-64,
      so the recomputation the literature charges for is free here except for the
      sign extension. Counting first is what would have said so -- the count
      exists now and puts the real figure at 204 of 1784 instructions.

- [ ] **Memory SSA / memory versioning.** Makes forwarding, DSE and dead-load
      elimination work cross-block on shared machinery instead of three
      intra-block passes.

      **Unmeasured, and its stated payoff needs restating.** It used to say
      "forwarding, DSE, and GVN"; there is no GVN item any more, because the
      e-graph is function-wide and already shares pure expressions across blocks
      -- see the closed elaboration entry. What is left is the memory side,
      which the e-graph genuinely does not model. What that is worth here is
      unknown: the intra-block passes are on at `-O1` and no measurement says
      how much they decline for want of cross-block information.

- [ ] **Loop unrolling.** Compounds with LSR; do it after. Unmeasured, and
      ranked here only by that dependency.

- [ ] **nsw/nuw/nnan/ninf op flags.** Without them the signed-ordering
      algebraic rewrites stay permanently rejected (see Decisions). Op-flag
      bitfield threaded through saturation.

      **Ranked low because it unblocks rewrites whose value is unmeasured.** It
      is a prerequisite, not a win: nothing says what the rejected rewrites are
      worth once they can fire. Counting how often their patterns occur in the
      corpora is cheap and would move this up or off the list.

- [ ] **Narrowing / type-width analysis.** **Last because it is blocked, not
      merely unmeasured**: it needs a cost model that can say "free only when
      the registers coincide", which nothing on this list provides. The loop
      index, the one instance with a measurement, has landed; what it left is
      below. **Attempted, measured, reverted, and
      the reason is a cost-model hazard worth knowing before the next
      attempt.**

      The concrete instance: **178 of 7696 instructions over `bench` and `live` are
      a sign-extension**, in every one of the 34 kernels, inside loop bodies -- an
      array index is `i32` in C and an address is 64 bits, so every subscript pays
      one. A `movsxd` of a value whose sign bit is known zero is a *zero*-extension,
      and `X86Movzx{I32, I64}` lowers to a 2-byte `mov r32, r32` -- always, even
      onto its own register, because an `I32` register's upper half is not
      zero (`X86Trunc` leaves it, and SysV leaves it undefined across a call).

      **Landed**: `Sext(x) -> Zext(x)` when `known_zeros` covers the sign bit
      (`apply_known_bits_rules`), fed by `indvar::record_nonnegative_indices`
      (`BLITZ_PASSES=-index-range`). Known bits alone can never prove a loop index
      non-negative -- `i + 1` may carry into the sign bit for all the bits say --
      so the fact comes from the loop's exit test: a parameter that enters `>= 0`,
      steps by a positive constant and is tested `i < n` before every back edge
      stays in `[0, n - 1]`. `movsxd` over the 24 `live` kernels went 80 to 32;
      cycles `-1.55%` geomean, min of two interleaved runs, 20 of 24 kernels
      faster and none slower by more than `0.45%`; `branchy_filter` `-10.5%`
      (large enough that layout is likely part of it), `bitscan` `-5.4%`,
      `histogram` `-4.8%`.

      **Then pricing the free widening as free regressed 234 rows across all four
      corpora** -- 165 of 180 `fuzz`, 58 `lit`, 5 `bench`, 6 `live`, everything
      that changed got worse. `X86Movsx` and `X86Movzx` are priced identically, so
      extraction had no reason to prefer the one that can vanish; setting the
      32-to-64 zero-extension to latency 0, size 1 made it prefer it, and made
      every class containing one look cheap. **A near-zero-cost node is an
      attractor**: extraction pulls subtrees through it that it should not.

      **Each `movsxd` became a `mov r32, r32`**, which is why static counts
      barely move (instructions `+0.06%`, copies `+2.0%` over the changed
      codesize rows) while cycles do: the `mov` is eliminated at rename where
      `movsxd` occupies an ALU. Making it vanish outright would need two things,
      and neither is a peephole: the allocator giving the index and its
      extension one register while both are live (Chaitin's move rule, an
      allocator-wide change to how edges are drawn), and a proof that the
      index's upper half is zero, which only its defining instruction can give.
      The remaining 32 `movsxd` are indices the proof refuses: a variable `<=`
      bound, a step down, or an index computed from one.

      The cost model still cannot say "free *only* when the registers coincide",
      which is a statement about allocation that a per-node cost cannot make --
      `P2`'s cost-model item again, the same prerequisite the exploration-rule
      experiment ended on. The zero extension is priced at its honest two bytes,
      which is enough to win the tie and too little to attract. `(uint8_t)x + 1` should not promote
      to i32. Domain: `(min_bits, signed)` per e-class.

### P2 -- x86-64 specialization (the differentiator)

This is where single-target focus is supposed to pay off. LLVM has ~10x the
isel patterns; we should beat it on the ones we implement.

**A non-goal blocks half of this tier.** The bit instructions, BMI and the carry
chain are not blocked on encoding but on *tinyc having no builtins*, and tinyc
is declared a test consumer rather than a product -- so under the current plan
they can never become reachable. They are marked below rather than ranked. The
cheapest unblock for the whole group is a small set of builtins in tinyc, which
is a decision to take deliberately or not at all; picking one of these items up
without taking it is picking up work that cannot land.

- [ ] **A `subsume` marker on rewrite rules**, so a rule can say its result
      *replaces* the alternatives rather than joining them (Fallin, 2026). The
      separate isel pass is gone -- isel is a rule family every new node runs --
      and a constant already ends a node's rewriting, which is subsumption by
      constant. What is left: isel classes still carry the generic op at
      infinite cost, which extraction skips on every visit.
- [ ] **The cost model is per-node and decomposable, and instruction selection is
      not.** Extraction minimizes a sum over nodes, so a pattern spanning several
      nodes cannot be priced as one thing -- which is what the materialization
      credit below, `saturate_isel`, and the `inf`-priced generic ops are all
      working around from different sides. *Exact Pattern-Aware Extraction for
      Equality Saturation via Bounded-Depth Tree Covering* (**Algorithms**, May
      2026) states the problem in exactly these terms and formalizes it as a
      weighted pattern cover on the AND-OR DAG, corresponding to tree covering in
      isel; *E-Graphs as a Persistent Compiler Abstraction* (arXiv 2602.16707) is
      the adjacent one. **Unranked on purpose**: no measurement says isel is where
      blitz is losing, and the two sections at the top of this document say where
      it is. This is here so the next person reaching for the cost model starts
      from the literature rather than from the workarounds.
- [x] ~~**A parents map, so the materialization credit can be exact.**~~
      Tried and closed: the exact charge loses. See the closed constant
      entry for the numbers.
- [ ] *(unreachable: needs builtins)* **Bit instructions**: `popcnt`, `bsr`/`bsf`, `tzcnt`/`lzcnt`, `bswap`, and
      `bt` itself -- the read form, whose result is a flag and so needs the
      compare seam rather than a value class. `bt` needs a cc-carrying node like
      `X86UcomisdCc` so an `Icmp` class can take its flags from a CF-only
      instruction with the cc rewritten `Ne -> Ult`.
      **The blocker on the rest is a source idiom, not the encoding**: tinyc has
      no builtins, so nothing reaches these rules. `bswap` (a 4-way `Or` of
      masked shifts) is the only plausible one to match today.
      `bts`/`btr`/`btc` are done in both register and immediate-index forms.
- [ ] *(unreachable: needs builtins, and a CPU feature knob)* **BMI/BMI2 when available**: `andn`, `bextr`, `blsi`/`blsr`/`blsmsk`,
      `shlx`/`shrx`/`sarx` (no flag clobber, no CL constraint), `mulx`.
      Needs a CPU feature level knob that does not exist yet.
- [ ] *(unreachable: needs a source idiom)* **Carry-chain `adc`/`sbb` proper.** A multi-word add has no source idiom
      in tinyc, so this needs a shape to match (`a + b`, then `c + (sum < a)`)
      or nothing reaches it. The `setcc`-free 0/-1 mask is done, `Ult` only:
      `Ugt` and `Ule` would need the compare's operands swapped, which is a
      different compare, and the signed conditions are not the carry flag at all.
- [ ] **Wider LEA coverage** beyond LEA2/3/4 and the 3-operand add already
      present.
- [ ] **Latency/port-aware DAG scheduling.** A uarch model (ports, latencies,
      throughput) is only tractable because there is one target. ~5% but it is
      exactly the kind of win the single-target thesis predicts.
- [ ] **Branch layout beyond loops**: `__builtin_expect` / likely-unlikely hints
      and profile-free heuristics for the non-loop edges. `block_layout_order`
      ranks successors by loop depth alone, so a diamond's arms are ordered by
      RPO position and nothing prefers the likely one.

### P3 -- Register allocation

- [ ] Register hints: prefer RAX for returns, ABI arg regs for last-use-before-
      call operands.
- [ ] Cross-block coalescing beyond copies; same value through a block param
      should prefer one register.
- [ ] **The splitter's victim heuristic.** `split::score_victim` is
      `live_range_length / loop_penalty`, which cannot tell a long-lived value
      read twice from one read twenty times -- on
      `regalloc/array_spill_frame_corruption.c` it picks a value stored once and
      reloaded 23 times, which is most of that program's +55%. **Two directions
      are closed by measurement** and a replacement has to beat those numbers
      rather than be reasoned from first principles: the Chaitin ratio (dividing
      by use count) costs 35 regressed codesize rows against 12, tried three
      times; and `insert_early_barrier_spills` cannot be gated on pressure
      because it runs before global liveness exists, while deleting it outright
      improves the corpus in aggregate but costs `args` seed 3 its compile.
- [ ] Better spill placement: split at loop boundaries, more remat shapes
      (currently leaf/free ops only).
- [ ] Per-param precoloring: today all params are skipped when the block
      contains a call; could be decided per param at each call point.
- [ ] **The constant-remat lever is still open and still worth taking.** The
      offenders are long-lived hash-consed constants: one `Iconst(3)` serving
      `arr[3]`'s index in the entry block and a `+ 3` twenty blocks later holds a
      register in between, and one fuzzer function had ~100 simultaneously live
      needing 117 colors. `mov reg, imm` is one instruction with no memory
      traffic, so the register is never worth keeping. Two implementations were
      reverted, **both on the seam refactor step 4 has since removed rather than
      on the policy**: a splitter pre-pass rematerializing at cross-block
      `Iconst` uses (sound, ~70 lines, dropped `-O1` overshoots from 14-18 to
      10-15, rejected by `BLITZ_VERIFY=strict` because segment points were fixed
      against the post-split schedule while coalescing moved instructions
      again), and re-emitting `Iconst` classes per block (62 lit failures).
      Not attempted: `StackAddr`/`GlobalAddr`, which segfault 7 lit tests on
      their own by defeating `build_mem_addr`'s folding check, and terminator
      uses, which need a copy at block end with a segment covering block exit.

### P4 -- Unblocks only if they gate measurement

- [ ] **Variadic function *definitions*.** The caller's half is done. The
      callee's needs one new pseudo-op -- SysV's 176-byte register save area
      has to name argument registers that are not declared parameters, which
      `Op::Param` cannot express -- and `va_arg` needs a *type* at the use
      site, so it needs builtins, which is the wall half of P2 is behind.
      Declaring one is a parse error until then.
- [ ] Switch/case + dense jump-table lowering (frontend + backend).
- [x] `>6` int / `>8` float args via stack, callee read side. A stack-passed
      double is read with `movsd`, not a `mov` of an `OpSize`, and the caller
      moves it out through the scratch GPR because `push` addresses no XMM
      register. `tests/lit/functions/stack_fp_args.c`. **Caller-side alignment
      is broken and moved to P0** -- it is a segfault, not an unblock.
- [ ] SysV struct-by-value passing/returning. Needs INTEGER/SSE/MEMORY
      classification and hidden-pointer return; the `unreachable!()` it hits
      today is listed in P0.
- [ ] Error recovery: emit a diagnostic instead of panicking on internal errors.

## Known bugs

**Nothing open.** At 400 seeds a shape `mixed`, `args` and `pressure` are all
400/400, the enumerated `abi` shape is 98/98, the saved corpus is 18 `fixed`
passing with nothing open, and `BLITZ_VERIFY` is green at `1` and `strict` across
all 566 lit tests.

The entry that used to stand here -- a register-sharing violation with no
behavioural symptom -- was a defect in the verifier's own inputs rather than in
the code it checked. See Closed.

**A green corpus is evidence about the shapes the corpus has.** The last two
wrong-value bugs were both in six-plus-argument functions that call something,
and the whole gate set -- 546 lit tests, 335 differential comparisons, 400 seeds
a shape -- was green while such a function summed its arguments to
`a+b+c+a+c+f`. One of them was *behind* a segfault: the misaligned stack killed
the program before its buffered output could disagree with anything, and the
wrong values only became visible once the crash was fixed. **Fix the crash
first, then re-read the output** -- a program that dies has not passed.

**Re-measure rather than trust that.** Entries have left this list without
anyone fixing them, and one went the other way -- a capacity failure that a fold
introduced. The files under `tests/fuzz/corpus/` are the durable artifact and
the seed is not, since `gen_c.py --seed N --shape S` only regenerates a program
until the generator changes.

**What the fixed ones are worth is the shape they kept having**, which is the
first thing to check on any wrong-value bug:

- **A block resolved an e-class to the wrong VReg** -- nine bugs, and the reason
  steps 1-4 of `docs/internal/refactor-roadmap.md` exist. `BLITZ_DEBUG=regalloc`
  dumps the final assignment, and a value with several VRegs where only one has
  the right register is the signature. `BLITZ_DEBUG=paramsrc` prints the
  block-parameter form of the disagreement directly.
- **Liveness measured against one instruction order while another is emitted.**
- **A pseudo-op's position taken for its value's position.** `Op::BlockParam`
  and `Op::Param` are markers; every parameter of a block already holds its
  register before the block's first instruction runs, whether the phi copies on
  the edge wrote it or the caller did. `Op::is_param_marker` is the one place
  that says which ops these are.

`CLAUDE.md` and `DEBUGGING-NOTES.md` carry these with the techniques that found
them.

**A corpus pinned at the width where it stops failing reports its own width back
as a pass.** All three shapes read 30/30 while seven programs miscompiled, and
the `-O1` allocation bug in `fixed/args-seed310.c` needed seed 310 of `args`.
`run_fuzz.sh` now defaults to 400 seeds of all three shapes, which is 164
seconds -- what the other harnesses already cost.

## Tech debt

- [ ] `docs/internal/split-pass-plan.md` Phase 8 and Final Audit are unchecked.
      The audit requires zero hits for `coalesce_aliases`; there are 25. Decide
      whether it is now load-bearing, then finish or amend the plan.
- [ ] File sizes, with no evidence of harm attached to any of them:
      `compile/tests.rs` 3751 lines, `egraph/algebraic.rs` 2289,
      `compile/mod.rs` 1865. A rule set being long is fine.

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
  measured 1.13, so blitz is in a wider regime than theirs -- see the experiment
  in P1 before concluding anything from that.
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
