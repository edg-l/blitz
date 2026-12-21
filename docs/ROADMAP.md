# Blitz Roadmap

## Goal

Produce the best possible x86-64 machine code. Blitz targets **one** ISA on
purpose: the optimizer can reason natively about addressing modes, flags, LEA,
multi-output instructions, and uarch behavior instead of laundering everything
through a target-neutral IR. Anything a portable backend has to generalize away
is fair game here.

The measure of success is how fast the emitted code runs against `gcc -O2` /
`clang -O2` on the same input, in CPU cycles.

**Where that stands: `x1.50` against `gcc -O2` and `x1.92` against `clang -O2`**,
geometric mean of the per-program cycle ratio over the 24 `live` kernels, from
`bash tests/run_perf.sh` (gcc 14.2, on a Zen 3 Ryzen 5 5600). Worst is
`byte_copy` at `x6.41`, then `matmul_rt` at `x3.72` and `state_machine` at
`x3.37`. With the references' vectorizers off (`PERF_NOVEC=1`) it is `x1.32`
and `x1.61`.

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
- **Spill traffic is no longer a gap.** 28 of the 1022 innermost-loop
  instructions over the 24 `live` kernels touch `[rsp+disp]`, 21 of them in
  `call_in_pressure`, and `sort_search` and `early_exit` have none left in their
  innermost loops. Removing 18 measured no cycles: a slot that hits L1 off the
  critical path costs nothing (`docs/MEASURED.md`).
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
ordering -- and the Belady entry in `docs/MEASURED.md` is what happened when
that rule was tried.

## Where the rest lives

- What to pick up next, the current state and how to work: `docs/WORKING-NOTES.md`.
- Everything tried and closed, with what it measured: `docs/MEASURED.md`. Read
  it before reopening anything; most of this document's settled questions were
  settled there.
- The register allocator's own record, eleven steps with the predictions that
  were wrong: `docs/REGALLOC.md`. Read it before starting in the allocator, the
  splitter or the block-parameter machinery.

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
- [x] **A signature the ABI layer cannot implement panicked.** `assign_args`
      hit `unreachable!()` on a type with no SysV class, and a call or function
      returning two values compiled with the second silently dropped. A struct
      cannot reach it -- tinyc passes one through memory and `Type` has no struct
      -- but `V128`, `Flags` and `Pair` can from any frontend. `abi::classify` is
      now the one statement of which types cross a call and in which register
      file, and `compile` runs `abi::check_signature` on the function and every
      call it makes before any pass, so the answer is a `CompileError` in phase
      `abi` naming the parameter. `codegen_checks::abi_rejects_*`.
- [x] **Probe the C surface the way the ABI surface should be probed.** Two
      rounds, 36 programs, one area of the language each, run against `cc`;
      the 31 that now pass are `tests/lit/csurface/`, the rest became the
      regression tests named in their commits. **Five backend bugs**, none of
      which any gate had seen: dead-pure-call elimination deleting a call a kept
      call reads (`ack(m - 1, ack(m, n - 1))` did not compile at `-O1`);
      unsigned division folded on the sign-extended constant; a variable shift
      writing RCX behind the allocator's back; a branch reading a call's flags
      because its read of the condition was in no schedule; a signature the
      ABI cannot express panicking. **Six silent frontend bugs**: a `for`
      declaration leaking into the enclosing block, literal types (`0x80000000`,
      `1L`, `010`), unsigned-float conversions, the conditional's result type,
      compound assignment evaluating its target twice, and `int a = 1, b = 2`
      assigning an outer `b`. The loud gaps it hit are closed too, except
      `sizeof(expr)`, which would need expression typing apart from codegen.
      **tinyc is inside every oracle's trusted base**: `run_diff.sh` compares
      blitz against `cc` on source tinyc parsed, so a frontend bug is reported
      as a blitz difference and costs a session in the wrong component.

      Two of the backend bugs hid behind `argc == 1`: every test ran with no
      arguments, so each argc-dependent branch was only ever taken one way.
      `run_diff.sh` now runs every binary a second time with two arguments.
      Its verifier caught the flags bug where every output comparison passed --
      run the `BLITZ_VERIFY` gates on new tests, not only the output ones.
- [ ] **A second implementation of the pass with the worst bug rate.**
      `regalloc::fast` was built for DWARF and turned out to be the highest-yield
      bug finder in the project: it found an `-O1` allocation bug within hours of
      being correct, and `BLITZ_VERIFY` over it found two more. That is ~350
      lines. The same is available for the scheduler (source order, no DAG) and
      the extractor (greedy, no cost model), and each would make a whole pass's
      bugs a disagreement `run_diff.sh` can see rather than an answer both levels
      give. **Treat this as a standing strategy, not the one-off it looks like.**

      **The scheduler's is done**: `schedule::scheduler::schedule_in_order`
      keeps linearization's order, moving only a division's projections up to
      it, and `-O0` uses it, so every `-O0`-vs-`-O1` comparison already compares
      two schedulers (`BLITZ_PASSES=+list-sched` / `-list-sched` swap them). On
      the corpus as it stands they agree everywhere: diff, both verify modes,
      fuzz and the saved corpus were green on the swap before it became the
      default.

      **So is the extractor's**: `extract::ExtractPolicy::FirstLegal` keeps
      each class's first node with an x86-64 form -- the operation as written,
      before any rewrite's alternative -- and `-O0` uses it, so the
      `-O0`-vs-`-O1` comparison is also an oracle for every rewrite rule
      (`BLITZ_PASSES=+cost-extract` / `-cost-extract`). It found two bugs on
      its first run, both invisible to cost extraction, which rarely takes a
      `sub`'s own flags when its value is used too: the barrier sort moving a
      branch's flags chain past the `proj0` that reads it (wrong code under the
      colouring allocator), and the fast allocator loading a flags
      projection's pair, which keeps no slot (`control/branch_on_pair_flags.c`).
      `-O0` code is 15% larger for it, which buys nothing anyone measures.
      Every pass that has a cheap second form is now covered; leave the item
      open as the standing strategy it is.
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
      the entry in `docs/WORKING-NOTES.md` for the two pieces it is missing and
      the one in `docs/MEASURED.md` for its numbers.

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
      -- see the elaboration entry in `docs/MEASURED.md`. What is left is the memory side,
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
      Tried and closed: the exact charge loses. See the constant
      entry in `docs/MEASURED.md` for the numbers.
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
400/400, the enumerated `abi` shape is 152/152, the saved corpus is 26 `fixed`
passing with nothing open, and `BLITZ_VERIFY` is green at `1` and `strict` across
all 614 lit tests.

The entry that used to stand here -- a register-sharing violation with no
behavioural symptom -- was a defect in the verifier's own inputs rather than in
the code it checked. See `docs/MEASURED.md`.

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
`run_fuzz.sh` now defaults to 400 seeds of each generated shape plus the 152
enumerated `abi` programs, about 190 seconds -- what the other harnesses
already cost.

## Tech debt

- [ ] Two types named `VRegSet` (`regalloc::interference` and
      `regalloc::vregset`), and two coalesce-alias chases (`coalesce::chase_alias`,
      `global_allocator::chase_u32`). Merge each pair.
- [ ] File sizes, with no evidence of harm attached to any of them:
      `compile/tests.rs` 3756 lines, `compile/mod.rs` 2515,
      `egraph/algebraic.rs` 1749. A rule set being long is fine.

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
