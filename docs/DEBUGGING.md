# Debugging

How miscompiles get found in this backend: what located bugs, what wasted time,
and the traps that cost a session each. The rules are in `CLAUDE.md` and the
tools in `README.md`; this is the method.

Written after a run that fixed nine wrong-code bugs. Ordered by how often each
thing paid off.

## The two bug shapes

Nearly every miscompile in this backend has been one of two things. Check both
before theorizing about anything else.

**1. A block resolves an e-class to the wrong VReg.** One e-class maps to
*several* VRegs and which is right depends on the block and the program point: a
class is re-emitted per block when its emitter does not dominate a use, the
splitter adds a VReg per reload, coalescing renames some. Instances found: a Load
address resolved against a pre-split snapshot; `Param` emitted lazily so each
branch arm got its own VReg and only one carried the ABI precolor; `compute_phi_uses`
resolving through the global map; barrier operands populated from the global map;
`compute_copy_pairs` naming coalescing's merge candidates from the global map, so
a parameter merged onto a VReg defined on the *other* arm of a branch.

*A consequence worth stating separately:* the wrong answer need not be read by
anything. Coalescing only decides which VRegs share a register, and every copy
around it stayed self-consistent -- the parameter's own copies wrote the merged
register correctly. What broke was the value that register held on the other
path. Both verifiers were silent for the same reason: def-before-use held and no
two *modelled* live ranges overlapped.

*Signature:* `BLITZ_DEBUG=regalloc` shows a value with several VRegs where only
one has the right register.

*Standing rule:* resolving a per-block question through the function-wide map, or
through a snapshot taken before the splitter ran, is a bug. The fix that removed
the guessing entirely was making barrier operands positional, so Phase 7 reads
roles by index instead of reconstructing them.

**2. Liveness is measured against one instruction order and a different one is
emitted.** Instances: Phase 7 computing a second barrier-group assignment after
allocation; `BlockParam` pseudo-ops sitting away from block entry, so a param
looked dead over the earlier part of its own block.

*Signature:* a register clobbered between a def and its use, where both look
correct locally.

**A sharper way to state both:** two parts of the compiler answer *the same
question* about the same value and get different answers. Liveness asks "which
register holds class C at this point" to decide interference; emission asks it to
write the copy. Any divergence is a bug, and the fix is to make one of them
authoritative rather than to patch the answer. The loop-latch bug was liveness
resolving a class at the latch's exit (nothing covers it once the header spills
the param, so: no VReg, value looks dead) while emission resolved it through a
full-range fallback (some unrelated block's reload). Both were wrong, and neither
was wrong *alone* -- fixing one turned 25 into -93, and the second into -134.

**A fourth shape, and it has a number that gives it away: the interference graph
and the pressure scan disagree.** `gpr_overshoot=1` at a *measured peak of 8 GPRs
live* against a budget of 14 is not a pressure problem -- it says the graph holds
edges reality does not, and the gap between the two numbers is roughly how many.
`BLITZ_DEBUG=split` prints `degree=` and `clique>=` beside each over-budget VReg
with the op that defines every neighbour, which names the false clique directly:
fifteen `Pure(Param(i))` markers all interfering because every parameter of a
function was modelled as resident at entry, when a stack-passed one's marker is
the load that fetches it. Whenever an overshoot is small and the peak is far
below budget, read the neighbour list before touching the spill loop -- five
spill rounds moved that overshoot not at all, because spilling cannot relieve an
edge that should not exist.

*A third shape, seen once:* **the compiler's own scratch register was
allocatable.** R11 was hard-coded as the scratch in four lowering paths and still
handed out by the allocator. Symptom was not a wrong register but a
*hang*: parking a cycle source in a scratch the copies themselves read rewrites
nothing, so the worklist never shrank. Whenever a fixed register appears in
lowering, check it is excluded from allocation.

## Method

**Perturb one input at a time and let the reference compiler validate the probe.**
This is the single most effective technique found. For a wrong sum: change one
term's source constant by a known amount, then require `cc`'s answer to move by
exactly that amount -- if it does not, the perturbation changed control flow or
aliasing and the probe is invalid, so skip it. Terms whose blitz delta differs
from the reference delta are the mis-contributed ones.

On a 64-line program with 365 vregs and 52 spill slots this located the fault in
one command ("all ten integer terms contribute zero, all eight array terms are
correct") after several turns of reading disassembly had produced only guesses.
Generalises to any wrong-value bug with separable inputs.

**Build the diagnostic before the fix.** `BLITZ_DEBUG=split` plus the
allocator-vs-splitter disagreement report turned a bug two prior sessions had only
hypotheses about into a measurement in ten minutes. Same for the property test
that found the copy-sequentialization bug: reasoning about that function had not.

**Prefer a check to an argument.** For the still-open bug, five candidate causes
are ruled out by a check that was run, not by reasoning: unwritten-slot reload,
two values sharing a slot, dropped phi copy, address resolution, copy
sequentialization. That list is worth more to the next session than any hypothesis.

**Validate the seed before believing the failure.** Two "miscompiles" were
nonterminating *programs*: the generator assigned to a loop counter in the body
while its interpreter ran `range(trips)` and ignored that, so it predicted an
answer for something `cc -O0` and `-O2` also hang on. Both are fixed, and
`run_fuzz.sh` now skips a seed its reference build cannot finish -- but the habit
generalises: run `cc` at two optimization levels on the exact file before
spending a minute on blitz.

**Start with `python3 tests/fuzz/triage.py <shape> <seed>`** (or a C file). It reduces the
program, names the passes that make it right when switched, runs `BLITZ_VERIFY=run` on it and
diffs the two listings. What follows is what it does and how to go on by hand.

**Reduce, then verify the reduction is still valid.** `tests/fuzz/reduce.py`
deletes lines while the reference still accepts the program, `cc -O0` and `cc -O2`
still agree, blitz still compiles it, and blitz still disagrees. One reference starts its
locals as zeros and the other as a pattern, so a reduction that lost an array's
initialisers and reads it makes them disagree. It cannot see other UB the reference
compilers agree on by luck, such as a missing return whose register happens to match.

*A reduction can also land on a different bug.* Reducing seed 18 produced a
program that was wrong both before and after the fix that made the original
correct -- worth keeping as a second reproducer, but it is not the regression test
for what was just fixed. Check the reduction against the pre-fix binary too: if it
fails on both, it is not the same bug.

**Change one thing and run the full battery.** Bundling two changes has cost a
manual isolation pass more than once.

*The exception, and how to tell it apart:* some fixes have parts that are each a
regression on their own. Modelling a block's parameters as live before their
markers made three programs stop compiling until the splitter was told to measure
the same thing and the routing target was told to act on it -- three edits, one
change. The tell is that the first part is *correct and useless*: it removes a
wrong answer and produces an honest failure instead. When that happens, measure
each part anyway, keep the numbers, and say in the message which part fails alone.

**Take the reference compiler's per-term values, not the perturbation's verdict.**
Splitting the generated `printf` into one call per term and compiling *that* with
`cc` gives the value each term should have; `read_frame.py --sum-chain` gives the
value the emitted code has. Two lists, compared. On a program at the allocator's
limit, `perturb.py` named five wrong terms where three were real -- changing a
constant moves the allocation -- and it missed a term entirely because that term's
initialiser had been deleted, so there was nothing to perturb.

## Traps that cost a session each

**A program that dies has not passed, and its output is not evidence either
way.** `corpus/fixed/stack_arg_alignment.c` was filed as a stack-alignment
segfault, and it was one. It was also printing 36 where 21 belongs, in a call
that ran *before* the crash -- stdout is fully buffered when it goes to a pipe,
so the fault threw away the wrong answer along with everything else, and the
program looked like it had produced nothing at all. Fixing the crash was one
`sub rsp, 8`; the wrong values behind it were a second bug at both levels.

So: when a program segfaults, fix the crash and then *re-read the output from
the top*, rather than moving on because the exit status is now 0. And when the
crash is somewhere in the middle, the terms before it are the ones nobody has
checked. Note this is not the fuzzer's fault -- `oracles.sh` compares the whole
of stdout and would have caught it. The bug was reachable only through a shape
the generator never emits, and the crash sat in front of it.

**Categorize test failures by message shape before believing them.** In
`tests/lit/run_tests.sh`:

| output | meaning |
|---|---|
| `FAIL: x.c` (bare) | asm CHECK pattern mismatch |
| `FAIL: x.c (expected exit N, got M)` | behaviour is wrong |
| `FAIL: x.c (compilation failed)` | the compiler's own error |

I twice recorded an approach as a dead end on the strength of a wall of failures.
Both times they were the third kind -- *missing coverage*, not wrong code -- and
one of those "impossible" changes turned out to be five lines. 88 of "106 tests
reject this" were `no register for addr` and `arg class not in class_to_vreg`.

**Do not trust a harness summary line.** `run_fuzz.sh` used to compile `-O1`
first and skip the seed on failure, so a level that could not allocate registers
hid whatever the other level did -- three `-O0` miscompiles sat behind `-O1`
compile errors for an entire session, and I read "all failures are compile
failures" off it as evidence that no miscompiles remained. It also ran under
`set -e` while running programs that legitimately exit nonzero, so it aborted
early and still printed a tidy count. Both fixed; the lesson generalises.

**A slow harness may be a hung compiler.** A fuzz sweep that seemed merely slow
was one `tinyc` at 99.9% CPU for six minutes on a single program. The tell is
`ps -o etime,pcpu -C tinyc`; `gdb -p <pid> -batch -ex 'bt 12'` then names the
loop in one command. `run_fuzz.sh` now runs each compile under `COMPILE_TIMEOUT`
and reports a hang as `HUNG`, so this cannot absorb a run again.

**Get a before/after number before believing a regression.** Correct liveness
keeps more values alive, which costs registers, and "the fuzzer reports 38
failures" means nothing without the same 40 seeds at HEAD. Stash, rebuild, run,
unstash: the two runs said wrong answers 9 -> 6 and allocation failures 28 -> 28,
which is the only reason the register-reservation change was defensible. Do NOT
copy the repo to do this.

**Rebuild the profile the harnesses read.** Every runner uses
`target/checked/` (optimized, `debug_assertions` on), so a `cargo build` of any
other profile leaves them testing the previous binary and reporting it green.
Build with `--profile checked -p tinyc -p blitztest`, or pass `TINYC=`.

Also note `run_tests.sh` runs each test at tinyc's default `-O1` only. A bug that
appears at `-O0` is caught by `run_diff.sh`, which compiles both levels -- so
leave such a test *unpinned* when it passes at both, and reach for
`// FLAGS: -O0` only when `-O1` genuinely cannot compile it.

**`BLITZ_VERIFY=strict` is a hard gate, not advisory.** A pass that is green on
393 lit, 265 differential and all unit tests can still be rejected by it -- the
constant-remat pass was, for a `MovMR` reading a register nothing wrote. Do not
ship past it.

**A compile error is not "safer" than wrong code here.** Both are caught by the
fuzzer, and a reproducer that gets as far as emitting instructions is the more
useful one. Fixing the splitter turned three compile failures into three
miscompiles; that was progress, and the fuzzer reported them either way.

## Tools, and what each is for

- `BLITZ_DEBUG=split` -- per-instruction pressure beside the live sets that
  produced it, every overshoot acted on, the committed plan, and when the coloring
  exceeds budget, each over-budget VReg with its defining op, degree and its
  neighbours' colors. First stop for "register pressure overshoot".
- `BLITZ_DEBUG=regalloc` -- the final VReg-to-register assignment. First stop for
  a wrong value.
- `BLITZ_DEBUG=phi` -- every phi copy as
  `arg <class> k=<const> <vreg> src=<reg> -> param <class> <vreg> dst=<reg>`,
  including the ones it skips and why. `k=` is the argument class's constant
  value when it has one, and that is what makes the bug visible in one screen:
  two copies with different `k` reading the same `src` cannot both be right. Ten
  copies reading RAX was the whole diagnosis.
- `BLITZ_DEBUG=waste` -- instructions a better choice earlier would have left out,
  each with its kind and the instruction it repeats or could have been part of:
  `compare`, `lea`, `copy`, `early-def` (a next value computed before the last read
  of the old one), `extension`, `loop-jmp`. For slow code, not wrong code.
  `tests/run_codesize.sh` baselines the count, so a rise fails the gate. A finding
  is a lead: the allocator may have had a reason the check cannot see.
- `BLITZ_DEBUG=fired` -- how often each transform in `trace::TRANSFORMS` was
  applied, one line per function. `run_fuzz.sh` tallies it into a table of transform
  against program shape, and a full sweep fails if one was never used. **A new pass
  calls `trace::fired` where it commits and gets a name in that list.** Reaching a
  transform is not testing it: plant a bug in it and see the sweep fail.
- `BLITZ_STRESS=<seed>` -- varies the register count the splitter plans for, the order
  registers are handed out in, the scheduler's order, which equal form extraction takes and
  which passes run. A finding of `tests/hunt.sh` names the seed it needs. Narrow it with
  `BLITZ_STRESS=<seed>:regs` (or `order`, `forms`, `passes`), and check whether it also
  fails with no seed.
- `BLITZ_VERIFY=run` -- runs the function's IR on a few inputs after every pass
  (`compile::interp`) and names the first stage that changed the answer, or the
  e-class whose forms are not equal. `BLITZ_VERIFY_SEED=<n>` picks other inputs and
  `bytes` takes every value of up to two 8-bit parameters. `BLITZ_DEBUG=interp` says how
  many inputs a function was judged on. It stops at the IR: scheduling, allocation and
  encoding are not run.
- `BLITZ_VERIFY=1` / `=strict` -- IR structure, canonical ClassIds, and at machine
  level: no surviving vreg, no read of a register unwritten on some path, no reload
  of a slot nothing stored. Cannot see a register holding the *wrong* value.
  Also `verify_register_sharing`: two VRegs live at one point must not hold the
  same register, checked against liveness **recomputed from the schedules as
  emitted**. That framing is the whole point -- the allocator's own graph would
  agree with itself.
  **Suspect the check's own inputs before the allocator when it fires.** The
  tempting inference is that `interference.rs` adds an edge per live pair, so the
  coloring cannot be at fault and the liveness it was given must differ. Both
  times this check has fired the answer was neither: the first was the check
  propagating a successor's block parameters into its predecessor's live-out (four
  reproducers), the second was its terminator-use set taken from a copy made
  before the allocator's spill loop renamed a rematerialized argument (three
  sessions, recorded as an allocator bug). It recomputes the
  pipeline's hardest analysis; it is not the simpler party.
  Both inputs are now derived inside the check from the schedules it is handed,
  and the report carries each value's own def/use sites beside the clash, so the
  two cases are told apart without a probe: `v110: def b2[148], uses b2[149],
  live out of b2` under a clash reported at `[167]` is liveness reaching past
  what the code supports, not an assignment the allocator got wrong.
  Gotcha when extending it: name everything by its coalesce representative,
  `phi_uses` included -- a merged-away VReg there has no def and looks live from
  function entry (101 false reports).
- `tests/lit/run_diff.sh` -- `-O0`-vs-`-O1` plus a `cc` oracle. Two oracles that
  fail differently; the self-consistency one is blind to a bug equally wrong at
  both levels.
- `tests/fuzz/run_fuzz.sh` -- UB-free random programs, both levels checked
  independently. Its `abi` shape is not random: `gen_abi.py` enumerates the
  argument surface (counts 0..25 x type mix x leaf/caller/busy x SysV/`ms_abi`) and each program's
  callee returns the 1-based index of the first argument that did not arrive, so
  the oracle's `printed 7, generator predicted 0` *is* the localization. Reach for
  it first on anything that smells like a calling convention -- it is 4.7s, and it
  found three defects on its first run that 1200 random programs had not.
- `tests/run_abi.sh` -- the same programs with one half compiled by cc. A convention both
  halves get wrong in the same way passes everything else. gcc's caller keeps nothing in
  XMM6 to XMM15 across an `ms_abi` call, so gcc alone does not notice one that is lost:
  `tests/abi/probe.S` does.
- `tests/fuzz/triage.py`, `tests/fuzz/reduce.py` -- see above.
- `tests/plant.py [patch...]` -- whether a check catches the bug it is there for. Each new
  check gets a patch in `tests/plants/`.
- `tests/fuzz/read_frame.py --sum-chain` -- every term of the final printf's add
  chain, read off the unmodified binary. Pair it with a `cc` build whose printf is
  split into one call per term; that pair is the first tool to reach for.
- `tests/fuzz/perturb.py` -- one-initialiser deltas, validated by `cc`.
- `tests/fuzz/compare_ref.sh <ref> [count] [shape]` -- the same seeds on both
  sides in its own worktree, reported per (seed, level) pair and by failure kind.
  This is how a change is judged; never a bare pass count.

`reduce.py` and `perturb.py` take `--opt=-O0`, not `--opt -O0`. argparse reads the
separated form as a flag and dies with "expected one argument".
- `gdb -batch -ex run -ex 'x/1i $pc' ./prog` -- names the faulting instruction.
- Pass bisection with `BLITZ_PASSES` (`+inlining` at `-O0`, `-store-forwarding` at
  `-O1`) localises a bug faster than reasoning does.

## Things known to be fragile

- Every phi copy, the coalescer and the allocator's parameter sets ask
  `cfg::resolve_block_param_vreg` which VReg a block parameter is; a second
  derivation of that answer is how three bugs happened.
- A division's pair and an ALU op's pair name values held in fixed or shared
  registers: a split or spill that renames the pair turns its projections into
  something else (a remainder read as flags, a `sub` downgraded to `cmp`).
  `fixed/args-seed126.c` and `fixed/mixed-seed151.c` are the reproducers.
- Slot numbering is one `regalloc::SlotAllocator` per function, threaded to
  both passes that spill (splitter, allocator), and each slot records which one
  owns it. So there is no number-range discrimination left to get wrong, and
  `BLITZ_DEBUG=slots` names the owner beside every access -- what a suspicious
  access means depends on it, since a splitter slot spans blocks. A spill op naming a slot no pass
  allocated is caught by an assertion in `compile/blocks.rs`; nothing downstream
  can see that shape, because the displacement is well-formed and the store
  writes it.
