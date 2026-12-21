# The register allocator's record

The structural work on the back end -- linearization, block parameters, the
splitter and the allocators -- step by step, with what each step measured and
the predictions that were wrong. Every step is done; this is kept because it is
what stops the next attempt repeating them. Read it before starting in the
allocator, the splitter or the block-parameter machinery.

Judge every step on the full battery (`cargo test --all-targets --workspace`,
`bash tests/lit/run_tests.sh` at `BLITZ_VERIFY` off/1/strict,
`bash tests/lit/run_diff.sh`) and per **(seed, level) pair** with
`tests/fuzz/compare_ref.sh <ref> 60 <shape>`, never on a bare pass count.

## Cheap things that make the rest easier — all DONE

None of these changes behaviour. Each one shrinks the surface or the risk of the
steps below, and they are worth doing first rather than carrying through a rewrite.
A, B and C were done before step 1; **D was a prerequisite of step 2** and is done.

**A. A CFG-versus-schedule agreement check, under `BLITZ_VERIFY`.** DONE, and
**deleted in step 4** once the fallback it guarded was measured dead. What
follows is what it found while it existed.
`verify::verify_cfg_schedule_agreement` compares, at every position both
representations name, the VReg a class resolves to through the map against the VReg
the schedule carries as an operand: an effectful op's role operands against the
barrier consuming it. Enforced at construction, where it is clean over the whole
suite; reported after the splitter, where it is not. It was expected to go with
step 3; it does not -- see the step 3 notes for what actually retires it.

**The number when it was written, over the 440-test lit suite: 0 disagreements at
construction, 16 programs disagreeing after the splitter.** Two shapes, and neither
was a live bug because neither consumer trusts the map first -- an effectful op reads
the barrier's own operand and falls back to the map only where no operand exists at
that index, and a terminator argument was read off `Op::TerminatorArgs` with no
fallback at all.

- **Two `SpillLoad`s of one class at the same point**, each with a segment of its own
  and both covering it. `ClassVRegMap::lookup` has nothing to choose by and asserts;
  `lookup_ambiguity` exposes that as a value so the check reports it. Also a missed
  CSE: one reload would do.
- **A reload whose segment does not reach the barrier that consumes it**, so the map
  still answers with the pre-spill VReg -- `v864 = SpillLoad(20)` at index 48 is what
  the `StoreBarrier` at index 152 reads, and the map at 152 says `v30 = StackAddr(0)`.
  Segments are keyed on raw instruction indices, and a later split round inserting an
  instruction ahead of one moves the point it was measured against.

Step 1 removed the terminator half of this check outright: block arguments no
longer have two answers to compare. What the check covers now is the effectful-op
role operands alone, and both shapes above are still reachable through those.

Step 3 made the construction-time half agree by construction as well, and step 4
retired the check outright: the fallback it guarded was measured to fire **0
times** over the whole lit corpus and 30 generated programs at both levels, so
`lower_effectful_op` no longer has one. The barrier is the only answer, and an
absent role operand is a `CompileError` naming the op instead of a quiet lookup
that may name a stale register.

Also found and left alone at the time, since it was a behaviour change and that
step was not: `populate_effectful_operands` resolved at
`ProgramPoint::barrier_point`, the barrier's index **plus one**, while
`lower_effectful_op` resolves at the raw index. Step 3 removed the question:
`populate_effectful_operands` resolves nothing at all now.

**B. Delete the stale plan references.** DONE. All 65 `Task N.N` references are gone.
A `Phase N` stays only where the repo defines the number: the pipeline's list in
`compile/mod.rs`'s module doc, and the allocator's own `run_phase3`/`4`/`5`. The
other 116 named the deleted plan's phases and collided with both of those -- "the
Phase 6 splitter" is not the pipeline's phase 6 and "merged away by Phase 3" is not
its phase 3 -- so those now name the pass. Where a comment's whole content was the
task number it states the constraint instead.

**C. One `block_param_map`, built once and threaded.** DONE.
`EGraph::block_param_classes` is the single scan, sitting next to
`rewrite_block_params`, the write counterpart. Six passes had their own copy;
`collect_block_param_vregs_per_block` and `split::find_block_param_vreg` ran theirs
from *inside* a per-parameter loop, so a block with 28 parameters walked every class
28 times to answer 28 questions one pass answers. Both now take the map
`compile/mod.rs` already builds once.

The fourteen parameter-VReg resolutions collapse to
`cfg::resolve_block_param_vreg`, which names the four sources and why the order is
what it is. Two of them were the same four-source chain written twice, in
`compute_copy_pairs_from_schedules` and `build_phi_copies`, with a doc comment on
the first saying it must match the second -- and they had already drifted: one
canonicalized the parameter's class before the lookup and one did not. Coalescing
merging onto a VReg the copy never writes is what `021d4ed` and `29e796d` were.

**D. One derivation of the CFG's edges. DONE, and a prerequisite of step 2.**
`cfg::successor_ids` answers it for one terminator, `cfg::successor_indices` for the
whole function, and `cfg::predecessor_indices` inverts that — all three over
`barrier::terminator_edges`, which was already the general form: each successor with
the arguments that edge carries.

Eight derivations went, not the five the scan found. `cfg::compute_rpo`'s inline
closure and `regalloc::global_liveness::cfg_successors` were *character-identical*
over 25 lines; `cfg::compute_idom`, `licm::build_predecessor_map` and
`licm::detect_back_edges` each had the same walk written differently;
`dce::block_successors` returned `BlockId`s rather than indices;
`cfg::compute_loop_depths` and `algebraic::propagate_block_params` had one apiece
that the window scan missed because neither is named for what it does.
`phi_simplify`'s own `terminator_edges` went with them.

This was a prerequisite rather than a cleanup because **step 2's core question is
per-predecessor**: "does every predecessor pass the same VReg at this position". Left
alone, step 2 would have reached for `build_predecessor_map` and become the *sixth*
consumer of a fact five passes already derived separately — the defect the rest of
this document exists to remove, reintroduced by the step meant to benefit from
removing it.

Same shape as A, B and C: behaviour-neutral, and byte-identical over the lit corpus
at both levels (`tests/run_identity.sh`, 671 identical of 674).

Not worth doing first: splitting the large files (no evidence of harm), and the `Op`
split -- that is step 7, and doing it early fights steps 1-4, which change what the
CFG holds.

## Duplication: do it first, except where first makes it worse — all DONE

Found by a 10-line-window scan over `src/` and `crates/`, filtered to production code
and then read. **Cleanups go before new work** — that is why A, B and C preceded step 1
and why step 0 preceded it too, and it is what keeps a rewrite from carrying somebody
else's mess through it. Every item here is behaviour-neutral, so each is one commit
gated by `tests/run_identity.sh` and the battery, which is the cheapest kind of change
this repo can make.

**The exception, and it is mechanical rather than a matter of taste: dedupe now only
where the result is what the owning step would have produced anyway.** Where deduping
first means inventing a shared helper that the step then deletes, you have not removed
a duplicate — you have added a third thing to keep in sync until the step lands, and
paid a rewrite for the privilege.

| what | when | why |
| --- | --- | --- |
| Five derivations of the CFG's edges | **DONE** (prereq D) | step 2's core question is per-predecessor; left alone it becomes the sixth consumer |
| `apply_splits_for_overshoot`'s 25 parameters | **DONE** | steps 2 and 5 both add state to the splitter, and each new piece threads through 25-argument signatures |
| `verify.rs`'s private `chase_alias` | **DONE** | one line, and a verifier's own copy of what it verifies is the worst place for a drift |
| `block_id_to_idx` rebuilt in six files | **DONE** | trivial, and steps 3b/4 churn that area |
| Two pairs of near-identical rule bodies | **DONE** | `egraph/` only, no interaction with any step |
| The generic-IR-op set in `lower.rs` and `cost.rs` | **DONE** (step 7) | the list *was* `PureOp`; both sites are now one `Op::Pure(_)` arm |
| `allocator.rs:319` / `global_allocator.rs:531` | **DONE** (step 6) | the fold deleted the per-block side outright |

Five of the seven landed before step 2, in five commits, each byte-identical over the
lit corpus at both levels. The two that wait are written up under the steps that own
them.

The three items not covered as prereq D, and what each turned out to be:

**`split::apply_splits_for_overshoot` took 25 parameters at 3 call sites, with 21
identical at every one.** Now four: a `RoundCtx` of what is fixed for the whole
`plan_splits` call, a `BlockCtx` of what the current block's liveness scan produced, a
`PlanAccum` of everything a split writes to, and the `Overshoot` itself — index,
class, excess and the `SplitScope` the finding path wants. The accumulator is what
steps 2 and 5 add their state to; before, each new field meant a 26th parameter at
three sites.

**`block_id_to_idx` was rebuilt inline in six files, fourteen sites**, always the same
map. `cfg::block_id_to_idx` is the one builder. Minor, and the sort of minor that
shows up in a profile: O(blocks) each time, and `commit_terminator_arg_vregs` built a
second one while `compile/mod.rs` already held it.

**Two pairs of near-identical rule bodies.** `algebraic.rs`'s
`apply_sub_zero_eq_ne_rules` / `apply_add_const_zero_eq_ne_rules` shared 36 lines and
are now one `apply_icmp_zero_rules` taking the inner operation and a closure from its
two children to the pair the new comparison names; the Sub rule is a one-liner and the
Add rule is its constant negation. `known_bits.rs`'s `Shl`, `Shr` and `Sar`
by-constant arms shared the same 25-line preamble, now `shift_by_constant`, which is
also the one place the out-of-range amount is rejected.

### Do not merge the two local liveness passes

`regalloc::liveness::compute_liveness` and `split::compute_local_liveness` are both
backward scans over a schedule from a live-out seed, and they look like an obvious
dedup. **They must differ.** The splitter's version counts a block's parameters as
live over the `BlockParam` marker run; the allocator's deliberately does not, because
extending the ranges the allocator *spills against* forces real spill code — measured
at 36 → 33 on the corpus, with a new pressure failure and an `-O0`/`-O1` behaviour
divergence, and reverted (`b5c0667`'s note). Modelling it in the splitter's
measurement and the interference graph only is what worked. A dedup pass that unified
them would silently reintroduce that regression, and the gates would show it as a
capacity loss with no obvious cause.

---

## Order, and why

| # | step | size | why here |
| --- | --- | --- | --- |
| 0 | Slot numbering gets a real representation | small | **DONE** — was a documented landmine, and a prerequisite for step 5 |
| 1 | Terminator args become VRegs in the CFG | medium | **DONE** — the representation defect, smallest slice with the biggest payoff |
| — | Prereq D and four cleanups | small | **DONE** — behaviour-neutral, before step 2; see "Duplication: do it first, except where first makes it worse" |
| 2 | Trivial-phi elimination over those VRegs | small-medium | **TIER 1 DONE** — measured: fewer spills and reloads everywhere, capacity unchanged. Tier 2 open |
| 3 | The remaining `EffectfulOp` operands become VRegs | medium | **DONE** — five slices, four byte-identical; the one that moved code found a pre-existing disagreement |
| 3b | Block parameters get VRegs in the CFG | small | **DONE** — four sources became three, and which survive was measured, not argued |
| 4 | Delete the reconstruction machinery (~312 sites) | mechanical | **DONE** — −313 lines, byte-identical. The map itself stays: five readers, each measured |
| 5 | Give the function-scope allocator a spill loop | medium | **DONE** — `args` 14/15 → 15/15 and byte-identical elsewhere. It converts *shape A* into spill code; shape B it cannot touch |
| 6 | Fold the two allocators into one | medium | only sensible after 5, or the spill loop gets duplicated |
| 7 | Split `Op` into pure / machine / pseudo | large | lowest priority, natural follow-on to 1-4 |

**Why not the spill loop first — and what the answer turned out to be.** The
argument below held: the spill loop landed after step 4 and was byte-identical
everywhere it did not engage, with no wrong-code bug of the kind this feared. What
the argument got wrong is the *prize*: it says the loop "would turn all 46
remaining capacity failures from compile errors into merely-slow code". It turned
one of them into slow code. The rest are shape B, where the values live at the
pressure point are the operands of the instruction there, and no spiller can help.

**Why not the spill loop first.** It is tempting: it is self-contained, the code to
crib from already exists in `allocator.rs`, and it would turn all 46 remaining
capacity failures from compile errors into merely-slow code — a strictly better
baseline to refactor against. But a spiller is *precisely* a pass that mints new
VRegs for existing classes, which is the thing the current representation handles
worst. `CLAUDE.md` states the hazard outright — *"Anything in lowering that
re-resolves a class on its own must account for spills and rematerialization — this
seam produced seven separate wrong-code bugs"* — and the constant-remat pass, which
is the same shape, was implemented and reverted twice on it. Adding a spiller before
step 4 means re-learning those bugs.

Correctness is currently good (no wrong-value program in the corpus at 60 seeds per
shape), so there is no urgency forcing the order the other way. Steps 1-4 are judged
by correctness gates that are green and comprehensive; capacity stays where it is
during them, which is annoying and not a regression.

---

## Steps 1-4: the CFG should state which register holds each value -- DONE

**Not "the CFG should hold VRegs, not ClassIds", which is what this heading said
and which the design settled against in step 1.** A committed operand carries
both: the `ClassId` because expression identity is what `build_phi_copies` asks
to tell an argument that *is* its target parameter from one that merely equals
it, what `Ret` lowering asks to fold a constant return, and what DCE and
canonicalization walk; the VReg because none of those answer "which register,
here". What steps 1-4 remove is the *resolution machinery* between the two, not
the class. Whether the class itself can leave is step 7's question.

### Root cause

**The CFG names pure values by `ClassId` — expression identity — while every
consumer after extraction needs *occurrence* identity: which register holds this
value, in this block, at this point.**

An e-class has no position. A block parameter fundamentally does, and blitz stores
`Op::BlockParam(block, idx, ty)` as an e-graph node, which makes a
position-dependent value look like a position-free one. So the back half of the
pipeline *reconstructs* position from a function-wide map, and every reconstruction
is a place to get it wrong.

The evidence, all of it already in the repo before this document:

- `CLAUDE.md`, key design decisions: *"An effectful op's operands are `ClassId`s in
  the CFG, not VRegs in the schedule, so the splitter's operand rewriting never
  reaches them… this seam produced seven separate wrong-code bugs."*
- Same file: *"One e-class can map to several VRegs, and which one is right depends
  on the block and the program point… Resolving a per-block question through the
  function-wide map, or through a snapshot taken before the splitter ran, is the
  single most common source of wrong-code bugs here."*
- Every wrong-code fix of the 2026-08-03 sessions replaced a class lookup with the
  VReg the schedule carries: terminator arguments (`f5ab27a`), phi destinations
  (`29e796d`), coalescing's copy pairs (`021d4ed`), a division's projections, a
  call's result (`8472e14`), a load's destination, a `Ret`'s value, and a compare's
  operand width (`9207141`).
- The constant-remat pass was implemented, measured and reverted **twice**, both
  times on this seam and never on its policy.
- Redundant block-parameter elimination (`src/compile/phi_simplify.rs`) is blocked
  on the same thing one level up: **one e-class is one expression, not one value**,
  so two predecessors computing the same expression share a class while each emits
  it into a register of its own — which is exactly what the phi reconciles.
- The size of the reconstruction machinery: **224** references to `class_to_vreg`
  and the per-block snapshots, **88** to `block_param_vregs`,
  `block_param_vreg_overrides` and `class_emitted_in`.

Chasing the splitter or the colourer is treating symptoms. Three attempts were
measured on 2026-08-03 — a Chaitin-Briggs simplify/select colourer, cross-round
victim dedup, and a routing-target change — and all were neutral or worse. They are
recorded under "Ruled out" at the end of this document.

### The fix

Extraction already decides, per block, which VReg carries each class. **Commit that
decision into the IR instead of deferring it to Phase 7.** The CFG becomes
VReg-based immediately after extraction, and class → VReg resolution happens in
exactly one place, once.

Then trivial-phi elimination is a small pass whose *operands* are unambiguous,
because a committed argument is a def rather than an expression. Its destinations
are not made unambiguous by that alone: removing a parameter leaves the block
naming a class no single predecessor's emitter dominates, so the removal has to
re-run linearization rather than patch it, and the target block re-emits the class.
That turns the question blocking the pass today into an explicit cost-model
choice — cheap for a constant or an address, and `src/egraph/cost.rs` already
exists to decide. It is the same mechanism the reverted remat pass needed. See
"Removal re-runs linearization" under the step 2 notes.

### What it buys, in order of size

1. **85-94% of block parameters go**, with their copies, their cliques, their slot
   routing, and their per-iteration store/reload traffic.
2. **Rematerialization becomes expressible** — the second big lever for
   pressure-bound code, and the reason two attempts at it failed.
3. The splitter's operand rewriting reaches everything, so pressure decisions stick.
4. The bug class that has consumed most sessions disappears, so optimization work
   stops being interrupted by miscompiles.

### Step 1 — terminator args — DONE

`EffectfulOp::Jump.args`, `Branch.true_args` and `Branch.false_args` are a
`TermArgs`: `Classes(Vec<ClassId>)` while the IR is still being transformed,
`Committed(Vec<TermArg>)` from `cfg::commit_terminator_arg_vregs` onward. One
discriminant per argument list, so a half-committed list is unrepresentable, and
the passes that run either side of the commit say which they expect
(`expect_classes`, `as_committed`) instead of agreeing by convention.

The commit runs at the end of linearization — after extraction and DCE2, before
scheduling and the splitter — and is the *only* place an argument class is
resolved to a VReg. It carries over the two answers `append_terminator_args` used
to consult: the block's own snapshot, and the parameter overrides for a
freshly-minted parameter VReg or a back edge passing a parameter straight
through.

**A committed argument carries both its VReg and its `ClassId`,** because they
answer different questions. `build_phi_copies` asks the class exactly once, to
tell an argument that *is* the parameter it feeds (a loop-carried value the slot
already holds) from one that merely equals it; no VReg comparison expresses that,
and nothing else reconstructs a VReg from the class.

What followed from it:

- `append_terminator_args` copies the CFG's list into `Op::TerminatorArgs` rather
  than resolving it, so the two cannot disagree and the agreement check lost its
  terminator half along with `param_override_vregs_per_block`.
- `collect_phi_source_vregs` no longer takes the e-graph or the class map at all,
  and `compute_copy_pairs`'s argument side is a field read. Both are the
  single-block path.
- `terminator_arg_classes` is gone; `terminator_arg_count` is what the argument
  numbering needs, and `terminator_edges` hands out the `TermArgs` itself.

`Committed` is deliberately not maintained past the splitter: slot routing takes
an argument out of the register file, which a list of VRegs cannot express.
`Op::TerminatorArgs` stays the post-split carrier because its operands are tagged
with argument indices and so can be missing one.

Judged by byte identity, since it changes no behaviour: 854 emitted-asm
comparisons against the pre-change compiler (440 lit programs and 90 generated
ones at both levels) are **identical, with 0 differing and 0 differing in
status**. 934 unit, 440 lit at `BLITZ_VERIFY` off/1/strict, 281 differential +
`cc`. Capacity is unchanged, as expected; the 36 shape-B failures are step 2's
prize.

Still on classes, and left alone on purpose: `Ret.val`, because lowering reads it
to materialize a constant return straight into the ABI register, and the
destination end — `cfg::resolve_block_param_vreg` still answers "which VReg is
this parameter" from four places. Step 4 deletes those; step 2 will ask that
chain for its self-reference test.

- `EGraph::rewrite_block_params(keep)` is already written and is the reusable half
  of removing parameter positions: it renumbers `BlockParam` nodes in one pass over
  a drained memo, because the new index of a surviving parameter is usually the old
  index of a removed one and any incremental rewrite collides.

### Step 2 notes — trivial-phi elimination — DONE, both tiers

`src/compile/phi_removal.rs`, on by default. What shipped and what did not:

- **Both tiers are in.** Tier 1: the source class's emitter dominates the block,
  so nothing is re-emitted and only the copies go. Tier 2: it does not, the block
  recomputes, and the dial decides -- removal when the class's extraction cost is
  at most one copy per incoming edge plus the parameter's slot in the clique.
  Tier 2 is tried first and tier 1 is the fallback, since the acceptance test
  below is a property of the whole removal.
- **The removal is not local, and the pass now proves its own result.** Removing
  a parameter means unioning its class with the source's -- the block's own uses
  still name the parameter, and a class whose only node was that parameter has
  nothing left to lower. But a union changes what *every other* list naming
  either class means, and composing several put a `CallResult` where a block
  re-emitted it: a second barrier instruction for one effectful op, which
  lowering asserts against. Predicting that composition was the wrong shape of
  fix. The pass removes, re-extracts, linearizes, and then checks that no block
  emits more barrier results than its own effectful ops produce; if it does, the
  CFG and e-graph go back exactly as they were. `Function` derives `Clone` for
  that reason.
- **Measured** (`tests/run_codesize.sh`, totals against the pre-step baseline):
  `lit` -1.6% instructions / -3.9% reloads, `fuzz` -3.1% instructions / -8.3%
  spills / -6.3% reloads, `bench` +1.1% instructions but -13% spills / -8.5%
  reloads. Per program on `bench` it is genuinely mixed: `hash_table` -O1 is
  -9.2% instructions and -29% spills, `binary_search` -O1 -42% spills, while
  `sort_insert` is +11% and `queens` +9%. Removing a parameter replaces a copy
  per edge with a live range that spans to the use, and on a recursive function
  that range now crosses a call.
- **Capacity is unchanged, with both tiers**: 180 (seed, level) pairs on all
  three shapes, 0 regressed and 0 fixed. The step's claim that this clears 36 of
  the 46 capacity failures does not survive measurement.

  **Why, counted on pressure seed 22** (97 parameters, which
  `count_trivial_phis.py` calls 90% redundant): 57 have predecessors passing
  *different classes* -- real phis, nothing can stand in for them -- and 27 carry
  a placed value (a `LoadResult`, `CallResult`, `Param` or `BlockParam`), which
  has no re-emission available. 13 were removed. The dominance and cost gates
  rejected nothing at all, so neither tier's condition is what binds. The 85-94%
  figure is measured on the pre-extraction IR by a tool that asks a weaker
  question than soundness does; at the point where the removal is sound, most of
  those parameters are not trivial.

  **The one lead worth following**, measured and then reverted: vetoing placed
  values even where the emitter *dominates* is stricter than soundness needs, and
  lifting that took seed 22 from 13 removals to 40. It also stopped pressure seed
  19 compiling at -O0 -- the parameter was holding apart a live range the
  allocator could then not colour. That is a splitter question, so it belongs
  after step 5 rather than here.
- `propagate_block_params` is still in place. It was to be subsumed, and tier 1
  does not subsume it: it merges a single-predecessor block's parameter with a
  *constant* argument, which is a class-level merge this pass does not make.

### Step 2 notes — the original design

`phi(v, …, v) → v`, self-references ignored, iterated to a fixpoint.

- The self-reference rule is what reaches loops: a value carried round a loop and
  never reassigned is `p = phi(p_init, p)`, whose operands reduce to `{p_init}`.
  Without it nothing in a loop is ever removable.
- Do **not** re-attempt it on `ClassId`s. That is what `src/compile/phi_simplify.rs`
  does and its module doc records both failures: removing the parameter reads a
  register only one path wrote (the machine verifier says so outright), and adding
  the sound dominance condition is too strong to win anything *and* still leaves
  programs wrong. That module is superseded by this step, not fixable in place.
- The entry block's parameters are the function's own. Never remove them.
- `tests/fuzz/count_trivial_phis.py` measures the prize off `--emit-ir` and needs no
  compiler change, so the number is checkable before and after.

#### Removal re-runs linearization; it does not patch it

**Analyse on the committed VRegs, remove on the CFG, then linearize again.** The
pass reads each block's snapshot *before* `commit_terminator_arg_vregs` runs, so it
mutates nothing; where it finds anything to remove it drops those parameters while
the argument lists are still `TermArgs::Classes`, and linearization runs a second
time over the reduced CFG.

**This is what makes the transform sound, not a tidier way to arrange it.** A block
parameter exists to reconcile two predecessors that computed the same *expression*
into different *registers* — one e-class, two values. Remove it and the block names
that class directly, but neither emitter dominates the block, so on some path
nothing has written the register it reads. What supplies the missing definition is
linearization's dominance filter re-emitting the class in the block. There is
nowhere else to put it: that is why the two `phi_simplify.rs` attempts either
miscompiled or needed a dominance condition strong enough to win nothing back
(`pressure` seed 22 returned to `gpr_overshoot=4`).

**That re-emission is lever 2, not a cost.** Trading a copy per incoming edge per
iteration plus a place in the parameter clique for one recomputation in the target
block is a win whenever the class is cheap to recompute — an `Iconst`, a
`StackAddr`, a `lea`, which is most of what these parameters carry. Re-emission is
linearization's decision and `src/egraph/cost.rs` is already there, so the choice
has a home for the first time. An in-place patch cannot consult a cost model
because it never makes the choice.

**One dial, with a derived default.** Remove a parameter when the extraction cost of
its class is below the copies it saves — one per incoming edge, weighted by loop
depth from `compute_loop_depths` exactly as the splitter weights spills — plus the
clique slot. Keep it otherwise.

**What patching in place would forfeit,** beyond being unsound: the classes that
were re-emitted per block *because* a parameter mediated them stay re-emitted, so
the redundant materializations remain; the schedule keeps the order it had with the
markers in it, so the liveness the splitter measures no longer matches the code
emitted — the second of the two bug shapes `CLAUDE.md` names; and coalescing sees a
copy set containing copies that should not exist. Any patch thorough enough to fix
those *is* the second linearization.

It would also be the larger job. Everything keyed on `(BlockId, param_index)` would
need patching in step with the removal: `block_param_vregs` (71 references),
`slot_spilled_params` (50), `block_param_map` (48), `block_param_vregs_per_block`
(38), `block_param_vreg_overrides` (16), plus `param_types` (77) and the
`Op::BlockParam` nodes (44). Re-linearizing rebuilds all of it, and
`EGraph::rewrite_block_params` already renumbers the nodes. Which is why the size
in the table is small-medium rather than the "small" this step was first written as:
small as a pass, medium as a pipeline change.

**Cost.** One extra linearization, paid only when there is something to remove. It
then runs over an IR with 85-94% fewer parameters, as do the scheduler and the
splitter — and the splitter is 72% of compile time. Expect net faster; measure it
with `tests/profile.sh` rather than asserting it.

**Judged by `compare_ref.sh` per (seed, level) pair on all three shapes**, plus the
correctness battery. `run_identity.sh` is the wrong gate here: this step is meant to
change the emitted code.

#### Two tiers, because triviality and self-reference are different questions

The same distinction `TermArg` encodes. A **self-reference** is an expression
question — "is this operand this very phi" — and `block_param_classes` answers it by
class, which is what `commit_terminator_arg_vregs`'s back-edge case already detects.
**Triviality** is a storage question, and the answer splits:

- **Tier 1, unconditional.** Every predecessor passes the *same VReg*. The value is
  already in one register on every path reaching the block, so removing the parameter
  needs no new definition and no cost model. This is where a class emitted once in a
  dominating block lands, which is most of a `pressure` function's parameters.
- **Tier 2, cost-gated.** Predecessors pass *different VRegs of the same class* —
  each computed the same expression into its own register, which is the case the
  parameter exists for. Removal needs the target block to re-emit, so it is the
  dial's decision.

Keeping the tiers separate matters for soundness as much as for quality: tier 1 needs
no justification beyond "same register", so it cannot be the thing that reintroduces
`phi_simplify.rs`'s "reads a register only one path wrote". If tier 2 ever has to be
disabled, tier 1 stands on its own.

#### It subsumes `propagate_block_params`

`egraph::algebraic::propagate_block_params` merges a single-predecessor block's
parameter with its incoming argument, and refuses unless the argument is *constant* —
its own comment says why: "merging with non-constant values can cause extraction to
schedule computations in the wrong block (the source computation may not dominate the
target block)". That is the dominance problem step 2 solves by re-emitting, so step 2
does the same job for **every** argument rather than only constants, and does it by
removing the parameter instead of merging two classes.

Deleting it also removes a hazard class rather than adding one. Merging is what makes
**two parameters of one block share an e-class**, which is why `build_phi_copies`
needs its `params_copied` dedup and why `remove_terminator_arg_operands` had to be
keyed on argument index instead of VReg (`f5ab27a`, a wrong-code bug). No merge, no
shared-class parameters, no dedup.

Check it against the corpus rather than assuming: the merge also feeds constant
folding across inlined boundaries, so confirm the folding still happens once the
parameter is gone instead of merged.

#### `src/compile/phi_simplify.rs` is deleted by this step

269 lines behind `--enable-phi-simplify`, off by default, superseded not fixed. Its
private `terminator_edges` duplicate goes with it. Leaving a second, class-based
trivial-phi pass in the tree next to a working one is how a later session picks the
wrong one.

#### This step needs a code-quality metric — DONE, and it moved the picture

Everything before it was judged by correctness and capacity, both of which exist.
Step 2's tier 2 is the project's first genuine **cost** decision: recompute here
versus copy there. `compare_ref.sh` cannot referee that — it reports whether a
program is correct and whether it allocates, not whether the code got better. So
ROADMAP P0-Measurement was a prerequisite of *this* step, and it is now
`bash tests/run_codesize.sh`: instructions, `.text` bytes, spills and reloads per
(program, level), 888 baseline rows across `lit`, `bench` and `fuzz`. Without it
the dial's default is unfalsifiable and the 85-94% number measures parameters
removed rather than code improved.

**The first table said something this step has to account for.** On the kernel
corpus `-O1` emits *worse* code than `-O0` on 7 of 15 programs, spills and
reloads every time — `hash_table` 223 instructions at `-O0` against 415 at `-O1`,
`matmul` 0 reloads against 23. Attributed with `FLAGS=--disable-licm`: LICM is
60% of the reloads and inlining most of the rest, with the other four passes flat
(ROADMAP P1 carries the per-kernel numbers).

That is a *policy* gap rather than a representation one, so it does not reorder
this document — but it bounds the claim at the top of this step. Removing 85-94%
of block parameters removes the phi copies and the terminator-argument clique; it
does not shorten a live range that spans a loop because LICM put the value there.
Expect step 2 to move the parameter counts and the `fuzz` capacity failures, and
expect the `bench` reload counts to stay put until the hoist decision consults
the same pressure the splitter measures. Judge it on the rows it should move.

### Step 3 notes — the remaining operands -- DONE

`Load.addr`, `Store.addr` and `.val`, `Call.args`, and the result classes
(`Load.result`, `Call.results`), the same `TermArgs` treatment step 1 gave block
arguments. Two members of the set are easy to miss because they are not in the
obvious list:

- **`Branch.cond`.** Resolved through the class map in two places nobody counts:
  `barrier::mark_branch_cond_barrier`, to force the flags-producing instruction into
  the last barrier group, and `compile/mod.rs`'s Phase 4b, to find the `Proj1` + ALU
  pair that must sort to the end of its group. Both run before the splitter, so both
  are currently right; both are resolutions all the same.
- **`Ret.val`.** Step 1 left it deliberately. It cannot simply become a VReg: lowering
  reads the *class* to fold a constant return straight into the ABI register
  (`egraph.get_constant`), which exists because trusting the register assignment there
  emitted nothing at all for `return 0` after a call, so `main` returned whatever
  `printf` did. So `Ret` wants the same both-fields shape `TermArg` has, or the
  constant has to be decided at commit time and carried.

Step 3 was expected to make `verify_cfg_schedule_agreement` vacuous so it could
go. **It does not, and the prediction was wrong about which change retires it.**
The check compares the class map's answer against the barrier's operand; slices
1-3 make the two agree *at construction* by seeding the barrier from the CFG, but
after the splitter the barrier's operand is rewritten while the map is patched
separately, and that difference still matters because `lower_effectful_op` falls
back to the map wherever a role operand has no register. The check guards that
fallback. It goes when the fallback does, which is step 4 deleting the map.

**Do it in this order, one commit each, gates between.** The fields are
independent, and the cheap ones first buy the shape before the hard one needs it:

1. `Load.addr`, `Store.addr`, `Store.val` -- one carrier each. **DONE.**
2. `Call.args` -- a list of the same carrier. **DONE.**
3. `Load.result`, `Call.results` -- *defs*, not uses. **DONE.**
4. `Branch.cond` -- one field, wide to land. **DONE.**
5. `Ret.val` -- last. **DONE.**

**Slice 1, as it landed.** `EffOperand` is the carrier: `Class(ClassId)` while
the IR is still being transformed, `Committed { class, vreg }` from
`cfg::commit_effectful_operand_vregs` onward, which runs beside
`commit_terminator_arg_vregs` at the end of linearization and resolves through
the *block's own* snapshot for the same reason that one does. Every segment
linearization makes is full-range, so the point inside the block cannot
distinguish two answers -- the block is what selects. `populate_effectful_operands`
now reads the committed VReg for a `Load`'s address and a `Store`'s operands
instead of resolving the class at the barrier point; `Call` still resolves, which
is slice 2. An operand with no VReg is a compile error naming the op rather than
a dropped operand, since the barrier's roles are positional and a dropped one
takes a `Store`'s value for its address.

Two things followed. `phi_removal` uncommits the operands along with the
terminator arguments, because a removal hands the CFG back to linearization and a
VReg from the previous one is an answer to a question the next one re-asks. And
`verify_cfg_schedule_agreement` keeps only its post-splitter half for these
roles: before the splitter the barrier is now a copy of what the CFG states, so
the two sides agree by construction.

Judged as predicted: **768 identity comparisons byte-identical** (708 lit, 60
generated at both levels), 0 differing and 0 differing in status;
`run_codesize.sh --check` 888 rows unchanged. 934 unit, 474 lit at `BLITZ_VERIFY`
off/1/strict, 298 differential + `cc`.

**Slices 2 and 3, as they landed.** `Call.args`, `Load.result` and
`Call.results` take the same carrier, and the commit function is
`cfg::commit_effectful_vregs` -- results included, because the VReg a `Load`
writes is the `dst` of the barrier instruction linearization emitted for it, so
committing it lets a consumer find that instruction without asking the map which
VReg carries the result.

What that deleted is the point: `populate_effectful_operands` no longer takes the
e-graph, the class map or a block index, and `add_call_precolors_for_block` no
longer takes any of the three either. Neither pass resolves a class any more.

**Slice 2 changed emitted code, and the disagreement it found was already
there.** `add_call_precolors_for_block` pinned each argument to its ABI register
through the *function-wide* map at the block's entry, while the barrier resolved
the same argument through the block's own snapshot at the barrier point -- and
for a class re-emitted per block those answer differently, so the pin landed on a
VReg the block does not define. It is the same stale answer `build_barrier_maps`
had, and `regalloc/call_arg_reemitted_in_block.c`, the regression test written for
that one, is one of the four lit programs that move. Four lit programs and one
generated program emit different code, all at `-O0`, all a different choice of
which block gets the ABI register directly and which keeps a `mov`. Nothing
regressed: `hash_table.c` -O0 224 -> 223 insts, `mixed-seed28` -O1 6199 -> 6196,
`pressure-seed1` -O0 6524 -> 6523, 885 other codesize rows unchanged, and 90
generated (seed, level) pairs with 0 regressed, 0 fixed, 0 changed kind.

Slice 3 is byte-identical to slice 2: 768 identity comparisons, 0 differing.

**Slice 5 needed no decision after all.** This step's open question was whether
`Ret.val` could become a VReg at all, since lowering reads the *class* to fold a
constant return straight into the ABI register -- so it wanted "the both-fields
shape `TermArg` has, or the constant decided at commit time and carried". The
carrier slice 1 introduced already keeps the class beside the VReg, so
`egraph.get_constant` still has what it asks for and nothing had to be decided
early. `Ret.val` is committed by `commit_terminator_arg_vregs` rather than by
`commit_effectful_vregs`, because its resolution needs the parameter overrides
that function already holds -- a `Ret` of this block's own parameter whose VReg
linearization minted fresh is not in the snapshot, which predates it.

`append_terminator_args` lost its block index, the e-graph, the class map and the
override map with it. **No point lookup survives in `compile/barrier.rs` or
`compile/mod.rs`**: neither file imports `ProgramPoint` any more. What
`build_barrier_maps` still takes the class map for is a different question --
which VRegs of a class this block defines, deliberately point-free.

**Slice 4 replaced the two derivations of the branch condition with one**, and
they turned out to agree everywhere measured. `mark_branch_cond_barrier` asked
the block's own snapshot at the block's *entry*; Phase 4b asked the
*function-wide* map at the block's *exit*. A flags-typed class is re-emitted in
every block that names it -- linearization forces that, since EFLAGS cannot cross
a block boundary -- so the function-wide map holds whichever block emitted it
first, and the two could differ. On this corpus they do not: 768 identity
comparisons, 0 differing. Both functions lost their `block_idx`, and
`mark_branch_cond_barrier` lost the e-graph and the map as well.

**State the prediction before each one.** These resolutions all run before the
splitter, where they are correct today, so each slice should be byte-identical on
`tests/run_identity.sh` and clean on `tests/run_codesize.sh --check`. A slice that
changes output has found a disagreement that was already there -- which is the
point of the step, but it means stopping to explain the diff rather than
recording a new baseline. Step 2's estimate went unchecked for a year because
nothing could check it; every step from here says what it expects first.

### Step 3b notes — block parameters get VRegs — DONE

The phi seam has two ends and step 1 fixed one. `BasicBlock::param_vregs` sits beside
`param_types`, written by `cfg::commit_block_param_vregs` at the end of linearization
with the other commits and cleared by `phi_removal` with the rest, since a removal
changes the positions themselves.

**The four ordered fallbacks are three, and which ones survive was measured rather
than argued.** A `BLITZ_DEBUG=paramsrc` probe over the regalloc and bench corpora and
30 generated programs at both levels, 123595 resolutions:

| source | answers | note |
| --- | --- | --- |
| the target block's own `Op::BlockParam` | 122223 | the only one that survives coalescing |
| the override linearization minted | **0** | deleted |
| the class map at the target's entry | 442 | of the 1372 the schedule leaves |
| what linearization recorded | 1370 | now `BasicBlock::param_vregs` |

The override answered nothing because linearization gives exactly those parameters a
`BlockParam` instruction of their own, so the schedule answers first every time. That
is a fourth measurement of the same fact: `ba3f1be` found the parameter overrides
inert in `commit_terminator_arg_vregs` and in `append_terminator_args`, and this is
the third consumer to lose them. What still reads them is Phase 7's snapshot
patching.

**Why it cannot collapse to one source, which the plan above assumed it could.** Split
by call site, `compute_copy_pairs_from_schedules` (post-split, pre-coalesce) has the
schedule and the CFG's record agreeing on **all 61592** resolutions where both
answer, so the record is exact through the splitter — as this section predicted. But
`build_phi_copies` (Phase 7, post-coalesce) has them differing on **49646 of 60631**,
because coalescing renames and the CFG's record is the pre-merge VReg. So the
schedule stays the first source and the CFG's record is the fallback, exactly as
`TermArgs::Committed` is not the post-split authority for an argument routed through
a slot. The class map keeps its place between them for the 442, where a reload
covering block entry is what the block reads; it differs from the record in 2 of
them.

Byte-identical: 768 identity comparisons against step 3, 0 differing; 888 codesize
rows unchanged.

### Step 4 notes — what to delete — DONE

Per-block snapshots, the three-times-patched map, `Linearized::block_param_vregs`
(now a copy into `BasicBlock::param_vregs` and read nowhere else),
`block_param_vreg_overrides`, `class_emitted_in`, and the `value_defs` guard in
`split.rs`. Judged by LOC removed with no behaviour change.

**Progress, and two items that are not deletable.**

- **`block_param_vreg_overrides` -- DONE**, see below.
- **The class map's readers in effectful lowering -- DONE.** Instrumenting every
  `.or_else(|| get_reg(...))` in `lower_effectful_op` showed **0 hits** over the
  whole lit corpus and 30 generated programs at both levels: after steps 1-3 the
  barrier's role operands answer every time. All of them are gone, the function no
  longer takes a `ClassVRegMap` at all, and `verify_cfg_schedule_agreement` went
  with them -- it existed to compare the map's answer against the barrier's, and
  there is no longer a consumer of the first. Net -256 lines, byte-identical.
- **`class_emitted_in` is NOT deletable.** It has a live reader:
  `phi_removal::source_dominates`, which is tier 1's dominance test. Deleting it
  means answering "does this class's emitter dominate this block" some other way,
  which is a design change rather than a deletion.
- **The `value_defs` guard in `split.rs` is NOT dead either.** Its comment
  describes a live miscompile it prevents: a parameter passing a dominating
  definition through shares the value's VReg, so routing it to a slot moves the
  *value*, and the predecessor's own initialising store becomes a reload of the
  slot it was about to write. What removes the guard is giving every parameter its
  own VReg, which is a design change, not a deletion.
- **The three-times-patched per-block map -- DONE.** `lower_terminator`'s
  `get_reg` was the last lowering reader, at **463 hits**, all of them the
  single-block path where `append_terminator_args` never runs so the schedule
  names nothing. All 463 name the register `Ret.val`'s *committed* VReg names, so
  `ret_value_reg` reads that instead and the map goes. With it went the whole
  `block_class_to_vreg` construction in Phase 7: the snapshot clone, the
  block-parameter patch and the coalesce-alias rename, 56 lines whose comments
  described three bugs each fix had to avoid. **Phase 7 no longer resolves a class
  to a VReg at all.**
- **`AppliedSplits` and the snapshot replay -- DONE.** `apply_plan_to` accumulated
  every segment and truncation it committed so they could be replayed onto each
  per-block snapshot, and the comment said exactly why: Phase 7 resolved
  effectful-op operands through those snapshots, so without the replay a spilled
  address resolved to its pre-spill register. Phase 7 stopped doing that one
  commit earlier, and every other snapshot read happens *before* the splitter --
  so the replay was mutating data nothing subsequently read. The struct, its
  `replay_onto`, both accumulators and the loop are gone, and the snapshots are
  now read-only pre-splitter data.

**What is left of the class map, and why none of it is dead.** Five readers, each
measured:

| reader | what it answers | why it stays |
| --- | --- | --- |
| `split::plan_splits` / `apply_plan_to` | the segments themselves | the splitter owns the map |
| `assign_param_vregs_from_map` | the function's own parameters at entry | no CFG field states these |
| `collect_block_param_vregs_per_block` | which VRegs are parameters, post-split | contributes **68** VRegs `BasicBlock::param_vregs` does not, all of them splitter reloads covering block entry |
| `resolve_block_param_vreg`, source 2 | a parameter's VReg where the schedule has none | answers **442** of 1372, and differs from the CFG field in 2 |
| the per-block snapshots | which VRegs of a class a block defines | `build_barrier_maps` wants *all* of them, which is point-free by design |

So **the function-wide map cannot be deleted**, and step 4's list was wrong to
say it could -- for the same reason step 3b's "collapse to one source" was wrong.
The splitter's segments are per-point facts about reloads, and no field on a CFG
node expresses them. What step 4 could remove was every *reconstruction* built on
top of the map, which is now gone.

**`block_param_vreg_overrides` is gone.** DONE, as step 4's first slice. It had five
consumers left after step 3b, and a probe over the whole lit corpus at both levels
(708 compilations, 11716 trace lines proving the channel live) found that **the map
is never populated at all** -- linearization's fresh-VReg branch does not fire on
anything we test, and zero of the five consumers ever changed an answer.

Deleting it needed more than that measurement, because "unreachable on the corpus" is
not "unreachable by construction". The construction argument is what made it safe:
the branch that mints a fresh VReg also pushes an `Op::BlockParam` instruction for it
*and* records it in `block_param_vregs`, so the fresh VReg reaches every consumer
through the schedule and through `BasicBlock::param_vregs` regardless. The map was a
third copy of a fact those two already carry. Each consumer now reads the block:
`commit_terminator_arg_vregs` (which is why `commit_block_param_vregs` runs first),
the slot-store filter, the allocator's per-block parameter sets, and Phase 7's
snapshot patch -- the last restricted to parameters whose stated VReg is not what the
snapshot answers with, since `insert_single` replaces a class's segments and patching
one the snapshot already resolves correctly would discard what the splitter recorded.

Byte-identical: 768 identity comparisons, 0 differing; 888 codesize rows unchanged.

It also unblocks the **slot-level verifier**: a reload must produce the class that was
stored. That check cannot be built on the current map, which reports false positives
on the splitter's own immediate store/reload pairs because it has collapsed each class
to one VReg. It is the only check that would see a spill routing a value to the wrong
cell, which nothing downstream can: the displacement is well-formed and the store
writes it.


---

## Soundness: three checks, one landed and two placed

The goal is the best x86-64 code, and every quality lever here moves a value between
registers, slots and recomputations — so each step should leave behind the invariant
that says it did so correctly. `BLITZ_VERIFY` covers structure and def-before-use;
these three gaps are what it does not cover, each with the step that should close it.

**None of them adds a gate.** The battery is four runs and stays four runs: new
invariants go *inside* the runs that already happen — 1 as a `debug_assert` the
`checked` profile already carries through every harness, 2 inside
`verify_register_sharing`, which only executes under `BLITZ_VERIFY`. The rule to hold
to is that the gate *set* is fixed and checks are added within it. A battery that
grows every time something is learned stops being run between every change, and
one-change-at-a-time is what makes attribution possible here.

**1. `vreg_types` completeness — DONE.** A `debug_assert` after scheduling, over
every VReg every block's schedule defines or reads. It holds across the whole lit
corpus and the generated one, and the `checked` profile carries it through every
harness, so it costs no new gate. What it guards: A missing entry is
not a pessimism: `lower.rs`'s `result_size` falls back to `OpSize::S64`, which turned
a flags-only 32-bit compare into `cmp r8,rdi` against a zero-extended `mov edi,-2`,
so `14 < -2` was true (`9207141`). The cause was a class **re-emitted in a later
block**, whose VReg the function-wide map does not keep because the per-block restore
is an `insert_single` that replaces segments. Step 2's tier 2 deliberately *increases*
re-emission — that is the remat lever — so it increases traffic through exactly the
mechanism that produced that bug. A one-line invariant, over every schedule after
linearization, would have caught it directly and costs nothing to keep.

**2. `verify_register_sharing` cannot see an illegal coalesce, by construction.** It
canonicalizes every VReg through `coalesce_aliases` before it counts registers
(`verify.rs:992`), so by the time it looks, two values that were merged are one VReg
and there is nothing to compare. Coalescing is where three wrong-code bugs landed
(`021d4ed`, `29e796d`, and the `briggs_admits_illegal_merge.c` investigation), and it
is the pass with the least verification. Closing it means comparing each merge against
liveness measured **on the schedules as emitted**, not on the post-coalesce naming.
Step 6 folded the allocators without closing this: the fold deleted a duplicate
rather than changing what coalescing is checked against, so the gap is untouched.
The `P0` entry that used to be cited here as the same gap seen from the reporting
end -- "the allocator's liveness disagrees with the emitted code's" -- was neither:
it was the check reading its terminator uses from a pre-spill-loop snapshot, and
it is closed. This one is still open and no reproducer names it.

**3. Nothing checks that a value is *right*, only that it is written.** Stated in
`CLAUDE.md` and worth keeping stated: the machine verifier is satisfied by a register
that holds somebody else's value. That is the differential harness's job, which is why
`run_diff.sh`'s two oracles and `gen_c.py`'s UB-freedom are load-bearing rather than
nice to have, and why no green verifier run should be read as "codegen is correct".

---

## Step 0: slot numbering — DONE

The three seams were `pre_spill_slots`, the splitter's per-round `first_slot`, and a
shift in `compile/mod.rs` that told the global allocator's slots from the splitter's
**by number range** (`slot_shift` / `pre_allocated_slots`). That last one was only
safe because `run_phase5` never allocates a slot, so `global_alloc_slots` was always
0 and the shift loop never ran — a hazard that would have fired the moment step 5
gave the allocator a spill loop, silently misclassifying its slots.

`regalloc::slots::SlotAllocator` is now one allocator per function, threaded to all
three passes that spill, and it records a `SlotOwner` per slot. The consequences:

- No range discrimination and no shift: `insert_early_barrier_spills`,
  `plan_splits` and `insert_spills` all call `alloc(owner)`, so the numbers are
  distinct by construction and the frame reserves exactly `slots.count()`.
- `SplitPlan::slots_allocated` and `GlobalRegAllocResult::spill_slots` are gone.
  Neither can report a private numbering, so a spill loop in `run_phase5` has to
  take its slots from the one it is handed.
- `BLITZ_DEBUG=slots` names the owner beside every access, which is what decides
  whether a suspicious access is suspicious: an early-barrier slot is stored and
  reloaded inside one block, a splitter slot spans blocks.
- A `debug_assert` in `compile/mod.rs` rejects a spill op naming a slot no pass
  allocated. Nothing downstream can see that shape on its own — the displacement is
  well-formed and the store writes it, so the machine verifier and the slot dump
  both read it as an ordinary slot.

Judged by byte-identical output rather than a pass count, since it changes no
behaviour: over the 440 lit programs and 180 generated ones at both levels, 982
emitted-asm comparisons against the pre-change compiler are identical, and every
failing pair fails identically (46 overshoots, 3 pre-existing division-projection
assertions). The overshoot message gained the count of slots already committed.

---

## Step 5: the function-scope allocator cannot spill -- DONE, it can now

`run_phase5` in `src/regalloc/global_allocator.rs` is `if converged { Ok } else
{ Err }`. There is no spill loop. Meanwhile `src/regalloc/allocator.rs` — the
per-block path, used only for single-block functions — has one:
`for round in 0..=MAX_SPILL_ROUNDS`, with an `interval_color` fallback. The
capability exists in the path that barely runs and is absent from the primary one.

This inverts the contract. A register allocator's contract is "always succeeds,
worst case with a lot of spill code." Blitz's is "the splitter must be perfect" —
which is why `split.rs` is 3142 lines, why it was measured marching one overshoot
forward for 27 rounds and re-choosing the same victim four times with a fresh slot
each time, and why every remaining corpus failure is a *compile error* rather than
merely slow code.

It also makes every splitter change a correctness gamble instead of a quality knob,
which is the wrong footing for a project whose goal is code quality.

Once this lands, the splitter's termination problem largely dissolves: it iterates
with a round limit and treats an empty plan as convergence, so today it cannot tell
"done" from "out of budget". Behind a real spill loop it becomes a heuristic that
improves code rather than a gate that must succeed, and the round limit stops being
load-bearing.

### What landed, and the prediction it refuted

`allocate_global` is a spill loop: build liveness, color, and where the coloring
does not fit, spill the VRegs it could not place and do it again.
`spill::insert_spills_global` is the function-wide form of the per-block
`insert_spills` -- the difference that matters is that a slot is allocated **once
per spilled VReg** rather than once per block, since a value's def and its uses
can be in different blocks.

**Stated before starting: programs that already allocate stay byte-identical, and
`pressure` goes from 14/30 to at least 25/30. The first held exactly. The second
was wrong, and how it was wrong is the useful part.**

Over the 90-program generated corpus at both levels: **161 identical, 0 differing,
and exactly one status change** -- `args` seed 3 at `-O0`, which had never
compiled, now does (395 instructions in `main`, 63 spills). Everything else that
compiled before compiles to the same bytes, which is the property the loop was
designed to have: its body only runs where the old code returned `Err`.

**`pressure` did not move at all, and a spill loop cannot move it.** Traced on
seed 15, the overshoot *grows* with each round: 3, 9, 12, 15, 18, 21, 23, then
flat. Spilling a value whose live range exists because it is an operand of the
pressure instruction cannot help -- the reload lands immediately before that
instruction and is live there too. This is shape B from
the terminator-arguments notes at the end of this document: a terminator passing 28 block arguments,
where the arguments *are* what is live at the point that overflows. No allocator
can place 28 values in 14 registers at one instruction; the arguments have to
leave the register file, which is `SplitPlan::operand_removals` and the splitter's
slot routing, not spilling.

So the loop stops as soon as a round fails to reduce the overshoot, and says
which of the three reasons it stopped for. Running the limit out committed 207
slots on seed 15 to buy nothing.

**What this corrects in the section above:** "every remaining corpus failure is a
compile error rather than merely slow code" is true, but the implication that a
spill loop turns all of them into slow code is not. It turns *shape A* into slow
code, which is what `args` seed 3 was. Shape B needs the terminator clique broken.

### Removing block parameters does not break the clique, and this is why step 2 bought nothing

The obvious next lever after step 5 was the placed-value veto in `phi_removal`,
which the handoff had flagged to revisit "after step 5": it refuses to remove a
parameter whose source is a load result, a call result or a function parameter,
*even where the source's emitter dominates the block* and so nothing would be
re-emitted. Lifting the dominating case had been measured once before, taking
seed 22's removals from 13 to 40 and costing `pressure` seed 19 at -O0, which was
read at the time as the allocator being unable to spill.

**Retried with the spill loop in place, and it is still a loss**: `args` seed 15
at -O0 stops compiling and nothing is gained, on exactly the shape the spill loop
cannot answer. Reverted, with the measurement in the code so it is not tried a
third time.

The mechanism is the part worth keeping. **Removing a block parameter does not
shrink the live set at the edge.** It converts a value that was copied into a
parameter into one the block names directly, and that value is live across the
same edge either way -- the parameter was never the thing occupying a register,
the value was. Which answers a question this document has carried since step 2:
why removing 85-94% of a program's block parameters moved capacity by nothing.

So the lever is not fewer parameters. It is fewer *values live at the edge*,
which means taking some of them out of the register file: `SplitPlan::operand_removals`
and `slot_spilled_params`, the splitter's slot routing. What limits that today is
recorded in the terminator-arguments notes at the end of this document: `detect_blockparam_slot_routing`
finds a parameter through `find_block_param_vreg`, which needs an `Op::BlockParam`
marker in the e-graph, and on `pressure` seed 22's 28-argument edge 16 of the 28
parameters have none -- linearization skips the marker for a parameter whose class
is already emitted when the block has at most one predecessor. **Step 3b changed
what is available here**: `BasicBlock::param_vregs` records a VReg for *every*
parameter, marker or not.

**Tried, and it is not the blocker.** With `find_block_param_vreg` falling back to
the CFG's `param_vregs`, `pressure` seed 15 goes from **0 of its 92 parameters
findable to all 92** -- and emits byte-identical code, on the whole corpus.
The routing decision rejects every one of them, because it routes a parameter
only where a block's parameters of one class outnumber that class's budget, and
no block on this program has that many. Reverted; nothing speculative kept.

**Which corrects the recorded diagnosis for this program.** The old note in
the terminator-arguments notes at the end of this document describes shape B as a 28-parameter block
clique that slot routing cannot see. On seed 15 the parameters are not the
clique: 50 of the 92 have no VReg in the class map at block entry at all, and the
other 42 share an ordinary value's VReg -- the pass-through case, where routing
the VReg would move the *value* and the `value_defs` guard correctly refuses. So
whatever is live at seed 15's pressure point, it is not a block's parameter list.

### The instruction, named

The spill loop's failure now reports where pressure peaks and what is there.
Every one of the six failing `pressure` seeds gives the same answer:

| seed | peak instruction | GPR live | of which its own operands |
| --- | --- | --- | --- |
| 15 | block 0 `TerminatorArgs`, 17 args | 20 | 17 |
| 19 | block 1 `TerminatorArgs`, 28 args | 18 | 16 |
| 21 | block 0 `TerminatorArgs`, 17 args | 20 | 17 |
| 23 | block 39 `TerminatorArgs`, 29 args | 20 | 17 |
| 24 | block 49 `TerminatorArgs`, 16 args | 18 | 16 |
| 25 | block 0 `TerminatorArgs`, 29 args | 19 | 17 |

So it *is* the terminator, against a GPR budget of 14 or 15. What the previous
entry established stands beside it rather than against it: the arguments feed
parameters slot routing will not touch, and the reason is not the missing marker
the old note blamed. It is that those parameters are the **pass-through** kind --
the parameter shares the incoming value's VReg, so routing it would move the
*value*, and `split.rs`'s `value_defs` guard is right to refuse.

**The obvious next change is to give every parameter position a VReg of its own**,
so a pass-through parameter is a parameter rather than an alias of the value and
routing can take it -- the "principled alternative" the `aa91e96` note names.

**Tried, and it is a clear loss: `args` 15/15 -> 11/15, `mixed` 15/15 -> 10/15,
`pressure` unchanged at 9/15.** Nine programs lost, none gained. Reverted.

Two things came out of it that are worth keeping written down.

**It is not just a cost, it changes what a phi copy has to do.** Dropping the
pass-through branch alone broke 33 lit tests and 31 differential comparisons,
because `build_phi_copies` deduplicates its copies on the parameter's *class* --
"one value, one copy". That is only sound while positions sharing a class share
storage, which is exactly what the pass-through branch arranges. With distinct
VRegs the second position's VReg was never written and its block read whatever
the register held. Re-keying the dedup on the destination VReg took it to 1 lit
failure and 1 differential, so that is the real fix for that half, but it is a
change to a delicate pass and it buys nothing on its own.

**The one residual failure names the next question.** With every parameter owning
a VReg, `regalloc/folded_addr_under_pressure.c` fails with all three of its
over-budget VRegs being block parameters, at a peak of 12 GPR live at a
`StoreBarrier` reading 4 of them -- not a terminator clique at all. The spill loop
excludes block parameters by design, because a phi copy on the edge writes them,
and slot routing declines because the block's parameters do not outnumber the
budget. **Nothing can relieve a block parameter under ordinary pressure**, and
that is a gap independent of shape B: the spill loop should be able to hand a
parameter to slot routing rather than skip it.

### Five attempts on shape B, and what the fifth found

The corpus baseline they are all measured against is `mixed` 15/15, `args` 15/15,
`pressure` 9/15 at 15 seeds a shape.

| attempt | result |
| --- | --- |
| Spill loop in the function-scope allocator (step 5) | **kept**: `args` 14/15 -> 15/15, `pressure` unmoved. The overshoot *grows* per round on the pressure shape |
| Narrow `phi_removal`'s placed-value veto to tier 2 | `args` 15/15 -> 14/15, nothing gained |
| Give every parameter position its own VReg | `args` -> 11/15, `mixed` -> 10/15, nothing gained |
| Let routing take a value-aliasing parameter, keeping the defining block in registers | 10 lit failures, 1 differential, `pressure` -> 5/15 |
| The same, plus the store the identity tests were dropping | **kept**: `pressure` 9/15 -> 10/15 at 15 seeds, 14/30 -> 17/30 at 30 |

**What the guard was protecting, which is not what its comment said.** The
comment names one hazard: the predecessor's initialising store has its source
rewritten to a reload of the slot it was about to fill, so nothing fills it.
Skipping the defining block's reloads answers exactly that, and it is not
enough -- the slot still ends up unwritten, by a second route.

Two identity tests decide whether a predecessor stores an argument to a routed
parameter's slot: `compile::mod`'s, by VReg (`arg != info.vreg`), and
`terminator::build_phi_copies`'s, by class (`canon_arg != canon_param`). Both
read "the argument IS the parameter" as *a back edge whose slot the forward edge
already filled*. For a parameter that names the value it carries, that equality
is instead the signature of **the one edge that must store**, so both tests
suppressed the only store there was. Measured on
`regalloc/shared_vreg_two_arg_positions.c`: three parameters of block 30 routed
to slots 6, 7 and 8, and every predecessor reporting `kept=false`. The program
compiled and printed 117 where `cc` says 106.

`SlotSpilledParamInfo::value_alias` now says which kind of parameter it is, and
both tests defer to it. The reproducer compiles at `-O1` for the first time and
prints 106, so its `-O0` pin is gone and it is back in the differential harness
at both levels.

**What it costs, and what it buys.** 703 of 708 identity comparisons unchanged;
2 differ, and both get smaller. Four programs that had never compiled now do --
the reproducer plus `pressure` seeds 14, 21 and 22 -- and `pressure` seed 4 loses
6 instructions and 3 spills. One row is a byte larger for one reload fewer.

### Step 5b: the edge is counted too, and that is what shape B was

The rule above counts a *block's parameters* against the budget. The other end
of the same edge went uncounted, and it is where the generated loops actually
overflow: `Op::TerminatorArgs` carries an edge's arguments as one instruction
because the phi copies it lowers to are a parallel copy, so 17 GPR arguments
occupy 17 registers at one point exactly as 17 GPR parameters do. Those
arguments' destination parameters are spread over blocks that are each within
budget, so the parameter rule never sees them, and nothing else can help: the
pressure loop spills values live *across* a point, and these are live there
because the instruction reads them.

**So slot routing gained a second trigger: an edge whose distinct arguments of
one class outnumber that class's budget must put the excess in slots.** Two
things had to be right for it to be sound, and the machine verifier caught the
absence of each:

- **Every use of a routed VReg has to sit where the edge's stores have run** --
  in a block one of the parameter's blocks dominates, or in the block defining
  the value an aliasing parameter names, which keeps that value in a register.
  A use anywhere else reloads a slot nothing wrote.
- **The store has to be able to read its value.** It goes in the source block, so
  the value must be defined there or live in on every path into it.

A third fix was needed underneath: a parameter routed by an earlier round was
skipped by the next but never claimed in `planned_victims`, so the pressure paths
were free to pick one as a victim and store a register it had given up rounds
ago.

**Candidacy is by destination, not by VReg.** The first version asked whether the
*argument's* VReg was a routable parameter, which holds only where the parameter
names the value it carries -- a phi copy stands between them otherwise. On the
wide edges that rejected 16 arguments of 16, and the rule fired on almost
nothing. An argument gives up its register when *every* position it feeds is
routable, since one position left in registers keeps the value there.
`find_block_param_vreg` falls back to the CFG's `param_vregs`, the only place a
pass-through parameter's VReg is stated; that fallback was measured as inert on
its own before this trigger existed, and is what makes it work now.

| | at session start | after step 5b |
| --- | --- | --- |
| `pressure` at 30 seeds | 14/30 | **28/30** |
| `mixed`, `args` at 30 seeds | 29/30, 30/30 | unchanged |

Code quality moves with capacity, since a routed argument stops forcing spills
around it: `pressure` seed 4 at `-O1` loses 55% of its instructions and 68% of
its spills, seed 16 34% and 51%. The cost is 1-4% more code on 9 generated
programs and 2 lit rows, where routing now fires and the allocator had coped.
Excluding rematerializable arguments was tried both ways to cut that -- as a
reason to route and as a candidate -- and both are worse (4-5 lit regressions
against 2), so neither is kept.

One bug came out of it that was not about routing at all: a store placed after
the last point its value is needed lands between a division and its projections,
which `lower.rs` asserts against because a projection reads a register its
producer still owns. Both store-placement sites skip projections now; the
splitter's own store after a def had the same latent hazard.

**What is left, and it is a different shape.** Two `pressure` seeds still fail,
both peaking at a `SpillStore` with 15 GPR live of which the instruction reads
*one* -- values live *across* a point, which is shape A, not the terminator
clique. The spill loop stops there reporting no progress with 4 of 5 over-budget
VRegs spillable, so the next question is why spilling those four does not reduce
the overshoot, not how to route more parameters.

### What the two remaining failures actually are

The `BLITZ_DEBUG=split` over-budget dump is misleading and cost a detour worth
recording: it lists nodes like `v939` with `def=<phantom or coalesced away>` and
degree 506, and `v939` is an `XmmSpillLoad` result that coalescing merged away
(`v241` into `v939`, then `v939` into `v190`). None of those reach the decision.
The list the spill loop acts on is built from the **post-coalesce**
`per_block_insts`, and on `pressure` seed 28 it holds six nodes, every one of
them real, unaliased and of the class it is counted in. **The overshoot is not
inflated by phantoms.**

Those six say what the shape is:

| VReg | class | colour | def | clique |
| --- | --- | --- | --- | --- |
| v332 | XMM | 16 | `b33 X86Addsd` | >=16 |
| v253 | XMM | 17 | `b9 BlockParam(9, 16, F64)` | >=12 |
| v269 | XMM | 16 | `b25 BlockParam(25, 0, F64)` | >=12 |
| v61, v64 | XMM | 17, 16 | `b27 X86Subsd`, `b27 X86Addsd` | >=11 |
| v19 | GPR | 18 | `b0 Iconst(4, I32)` | >=7 |

So it is **XMM pressure with block parameters inside the clique** -- a 16-wide
XMM clique against a budget of 16, two of whose members are parameters of
*different* blocks. The spill loop reports 2 spillable of 5 for exactly that
reason, and this is the gap already named above: nothing can relieve a block
parameter under ordinary pressure. Slot routing declines because each of those
blocks is within budget on its own parameters, and the XMM/call rule declines
because the pressure point is not a call.

**The third trigger was tried and it miscompiles.** Walking each block's
per-instruction pressure and routing the parameters live at any point over
budget *does* fix both -- seeds 24 and 28 compile -- and it makes five other
programs print wrong answers: `pressure` seed 14 prints 1730 for 1788, `mixed`
seeds 14, 15 and 28 are wrong at both levels. Reverted.

The obvious explanation is wrong, which is the part worth keeping. The two rules
that work each decide *at an edge*, where the store's source register is known;
this one decides anywhere, so the guess was that some predecessor's store reads a
register nothing wrote there. Requiring every edge into the parameter to pass the
same `defined_here` test the edge rule applies changes nothing -- the same five
programs fail identically.

**Bisected instead, and it named one parameter.** Capping how many parameters the
rule routes and walking the cap up, `mixed` seed 14 turns from 224 into 225 at
exactly one routing: block 6's parameter 0. At that cap the parameter gets *no
phi copy and no slot store* -- nothing writes it, and the block reads whatever
the register held.

That found a real defect in the store decision, which is now fixed and kept (see
below). It is **not** the whole of rule 3's miscompile, and the hunt was carried
past it far enough to rule several things out:

- **Both predecessors do store.** With the back-edge criterion in place, block 6's
  two incoming edges each keep their store (`b4 -> 6 p0`, `b8 -> 6 p0`), and the
  slot's traffic shows both -- a store, two reloads, a second store, a reload.
  The "one store for two predecessors" reading of the earlier trace was the old
  criterion suppressing one of them, and it is gone.
- **It is not a def-before-use fault.** `BLITZ_VERIFY=1` is silent on the
  miscompiling program, so every register the emitted code reads is written on
  every path. This is a *value* error, which is the differential harness's
  department, not the verifier's.
- **The forward edge's store is a slot-to-slot move** (`mov rax,[rsp+0x288]` then
  `mov [rsp+0x40],rax`), and `[rsp+0x288]` is written exactly once in the whole
  function.

Carrying the hunt on from there found the second defect, and it is also a real
one in shipping code (see "A store must not overwrite a slot its own block still
reads", below): `mixed` seed 14 now compiles correctly under rule 3.

**Rule 3 is still not landable.** With both defects fixed it takes `pressure`
from 28/30 to 30/30 -- seeds 24 and 28, the two this document has been tracking,
both compile -- and it costs `pressure` seed 14 and `mixed` seed 15, which print
wrong answers at `-O1` while staying right at `-O0`. Bisected the same way,
`pressure` seed 14 turns at routing #94, block 43's parameter 1, at a pressure
point in that parameter's own block.

Both known culprits sit at a point inside their block's run of `BlockParam`
markers, which is the region the first rule already accounts for -- so the
obvious third guard is to skip those points and leave them to it. **Measured, and
it does not fix either program**: the same two still print the same wrong
answers.

**And the third culprit's slot is well-formed**, which is the finding that should
redirect the next attempt. Block 43's parameter 1 routes to slot 90, whose entire
traffic is one store and one reload; the only edge feeding it (`b21 -> 43 p1`)
keeps its store, is not a back edge, and its argument is not the parameter. There
is nothing wrong with what routing did to that parameter. So the bisection
identifies the routing that *triggers* the wrong answer, not a routing that is
itself wrong: the remaining miscompile is most likely a separate latent defect
that the changed allocation exposes, consistent with it being wrong at `-O1` and
right at `-O0`.

### Step 5c: the third rule lands, and the corpus is clean

**`mixed` 30/30, `args` 30/30, `pressure` 30/30 at 30 seeds a shape -- every
generated program compiles and prints what the generator predicted, for the first
time.** The rule that does it is the third trigger, with the one guard the hunt
below produced.

Two dials, both measured rather than chosen:

- **When it fires.** Only where spilling cannot answer the overshoot: every value
  live at the point that is not a parameter is one the pressure loop can spill,
  so the rule stands down unless the excess is more than half of them. That
  factor is the dial. At 1 the corpus is `mixed` 29/30 and `pressure` 29/30 with
  44 regressed fuzz rows; at 1.5, 30/30 and 29/30 with 113; at 2, 30/30 and 30/30
  with 119. Turn it down to trade capacity back for size.
- **How far it routes.** Down to the budget. Stopping at "budget plus what the
  pressure loop can spill" is cheaper -- 45 regressed rows instead of 119 -- and
  costs a program on each of `mixed` and `pressure`, so it is not what landed.

**The cost is real and is the reason to keep the dial visible**: 119 of 180 fuzz
rows and 22 lit rows get bigger, the worst at +33% bytes and +97% spills on a
pressure test. That is the trade this rule makes -- a program that does not
compile is worse than a large one, and every one of these is a register-pressure
stress program. On the `bench` kernels, which are what code quality is judged on,
2 rows move.

### The wrong term is named, and it is one value reading another's storage

`read_frame.py --sum-chain` run against both binaries -- the correct one and the
one rule 3 produces -- gives chains that align term for term, and they diverge at
exactly one row:

| term | correct | rule 3 |
| --- | --- | --- |
| 10 | **0** | **-58** |
| 11-23 | 14, 27, 43, 26, -47, -7, 14, -1, 2, 5, 8, -58, 819 | identical |

Every later term is the same and the running totals stay 58 apart, which is
exactly 1788 - 1730. **One term reads -58 where 0 belongs, and -58 is the value
term 22 legitimately adds in the same sum.** So this is not arithmetic going
wrong: a value is reading storage that belongs to another value.

That is the backend's most common wrong-code shape, and the slot was where it
was. `ParamGroup` is keyed by **VReg** and gives every position naming that VReg
**one** slot, on the grounds that one VReg is one value. On this program exactly
one routed group spans two blocks -- `VReg(167)`, parameter 0 of block 42 and
parameter 0 of block 43 -- and **both positions carry the same e-class**, which
is what the grouping takes as proof that they are one value.

They are not. **An e-class is one expression, not one value**, and a block
parameter is position-dependent -- the root-cause statement this whole document
opens with. Two blocks' parameters can share a class and hold different values at
their own entries, and one cell cannot carry both. Refusing a group that spans
more than one block turns 1730 back into 1788, and takes `mixed` from 29/30 to
30/30 in the same change: the long-standing `mixed` seed 24 failure was this too.

The rules that decide at a block entry or an edge never reach that shape, which
is why the guard sits on the third rule alone. The reproducer is
`tests/lit/regalloc/multi_block_param_group.c`.

The tools that found it, in the order they were used: the bisection harness
(`BLITZ_RULE3_LIMIT` around `route.insert`) named the routing, `read_frame.py
--sum-chain` named the term and its wrong value, and `BLITZ_DEBUG=slots` showed
the cell they shared.

### A store must not overwrite a slot its own block still reads

Found by the bisection above and fixed independently of it, because it is a
defect in code that ships.

A slot-routed argument's store goes after the last point its value is needed.
That accounted for the *argument's* uses and not for the block's reloads of the
**same slot**: the store carries the value the next iteration receives, so a
reload standing after it reads this iteration's parameter out of a cell already
holding the next one. On `mixed` seed 14 the slot's traffic is store, reload,
reload, store, reload -- and that last reload is one iteration ahead, which is
the whole of 224 becoming 225.

The store's position is now the later of the argument's last use and the block's
last reload of that slot. No output changes today (888 codesize rows unchanged,
474 lit, 299 differential), because nothing currently routes a parameter whose
block reloads it after the store -- the corpus reaches that shape only with the
third rule enabled. It is a latent bug fixed with its reproducer recorded rather
than a quality change.

The other candidate is still untried: let the spill loop hand a parameter to slot
routing rather than skip it.

### What the bisection fixed: a back edge is not "the VRegs are equal"

An argument whose destination parameter is slot-routed needs no store on exactly
one kind of edge -- a **back** edge, where the forward edge into that block filled
the slot before the loop began. `compile::mod` decided that by asking whether the
argument's VReg equalled the parameter's, and `build_phi_copies` by asking whether
their classes were equal. Both are proxies for identity, and identity is not the
question:

- **VReg equality is not identity.** Two values share a VReg whenever
  linearization had no reason to give them separate storage. On seed 14 the
  argument is `ClassId(300)`, the constant 0, and the parameter is
  `ClassId(178)`; they share `VReg(667)`, so the test suppressed the only store
  that parameter had.
- **Class equality is not "already filled".** Replacing the VReg test with the
  class test breaks 2 lit tests and a differential comparison, because an
  argument that IS its parameter on a *forward* edge is the one edge that must
  store.

The criterion is now stated directly: skip the store only when the argument is the
parameter **and** the edge is a back edge, which `cfg::dominates` answers. It
costs nothing and pays: 47 codesize rows change, **every one of them smaller**,
with `regalloc/param_shadow_seed13.c` at `-O0` losing 4.4% of its instructions and
21% of its spills. All gates green and the corpus unmoved at `mixed` 29/30, `args`
30/30, `pressure` 28/30.

---

## Step 6: two allocators -- DONE (`63e2f1b`)

**Closed.** The step was "one allocator, not two", and there is one. The code-size
cost it exposed is a victim heuristic rather than a structural seam, so it moved to
`ROADMAP.md` P3 with the measurements that close two of its directions; baselines
record the 12 rows. What follows is the record.

`allocator.rs` (per-block, spill rounds, interval colouring) and
`global_allocator.rs` (function-scope, primary) did the same job twice, with the
capabilities split the wrong way. A single-block function is a special case of the
general one, not a separate algorithm.

**`func.blocks.len() == 1` is gone and the per-block allocator with it** -- 1620
lines deleted against 20 added, `allocator.rs` down to `RegAllocResult`. The
helpers the fast path was the last consumer of went too: `cfg::compute_copy_pairs`
and `cfg::collect_phi_source_vregs`, which derived the copy set a second way, and
`precolor::add_div_precolors` / `add_shift_precolors`. Behind them a dead-code
cascade: `coloring::interval_color` and `spill.rs`'s entire second victim selector
(`select_spill`, `select_spill_for_class`, `spill_score`, `spill_fallback_score`,
`find_pressure_point`, `compute_next_use`). The live scorer is
`split::score_victim`.

**The div precoloring was a live behaviour difference, not just duplication.**
`add_div_precolors` pinned a dividend to RAX, which the function-scope path
deliberately stopped doing in `1851865` after two live quotients both took RAX and
the second destroyed the first. Single-block functions were still getting the old
behaviour, and removing it **fixes two miscompiles**: `mixed` seeds 137 and 196.

**What the fold cost, and what is still open under this heading**: 12 regressed
`run_codesize.sh` rows, and one new capacity failure (`mixed` seed 57, with seed 92
widening from `-O1` to both levels). `mixed` at 200 seeds goes 191/200 -> 194/200,
so it is one fewer failing seed overall, but seed 57 is new. The 12 rows are the
subject of the two sections below; neither is fixed.

### Measured: the general path handles them, and emits worse code

Sending every single-block function down the multi-block path is **correct** --
474 lit and 299 differential comparisons pass unchanged, and 686 of 708
disassemblies are byte-identical, so only the functions that actually take the
fast path move at all.

**It costs 12 lit rows.** `regalloc/array_spill_frame_corruption.c` is the worst:
+60% instructions, 1 spill becoming 9 and 2 reloads becoming 33 at `-O0`, with
`float/basic_arithmetic.c`, `stack/multi_stack_slot.c` and
`globals/multiple_globals.c` each gaining a spill they did not have.

**And the coloring is not the reason.** `BLITZ_DEBUG=slots` attributes the seven
slots on that program: five to **early-barrier live-range shortening** and two to
the **splitter**, neither of which the fast path runs. One splitter slot is
stored once and reloaded 23 times. The block's pressure does reach the budget of
14, so those passes are not firing on a phantom -- they are pre-spilling where
the per-block allocator's coloring succeeds with a single spill.

So the sentence above ("a single-block function is a special case of the general
one, not a separate algorithm") is right about the allocators and wrong about the
pipeline. **What blocks step 6 is not the merge; it is that the passes in front
of the allocator spill before knowing whether the allocator needs them to.**

### And the pre-passes cannot simply be skipped

Two follow-up probes, both measured:

- **Skip the splitter for single-block functions and let the global allocator's
  spill loop cope**: 159 of 474 lit tests fail, most of them compilation
  failures. The spill loop is not a substitute for the splitter even on one
  block.
- **Keep the splitter, skip only the early-barrier pass** (which owned 5 of the 7
  slots): all 474 lit and 299 differential pass, and the cost drops from 12
  regressed rows to 8 -- but `regalloc/array_spill_frame_corruption.c` is still
  +55% instructions with 29 reloads against 2, because the two remaining slots
  are the splitter's and one of them is reloaded 23 times.

**So the splitter's victim choice is the thing to fix, and the obvious fix is
wrong.** `score_victim` is `live_range_length / loop_penalty`, which cannot tell
a long-lived value read twice from one read twenty times. Dividing by the use
count -- the standard Chaitin ratio -- is a **large** loss: `pressure` 28/30 ->
24/30, `mixed` 29/30 -> 28/30, 30 regressed lit rows and 157 regressed fuzz rows.
Reverted. Preferring long ranges outright beats preferring cheap ones here, and
whatever replaces it has to be measured against those numbers rather than
reasoned from first principles.

**Re-measured after the fold, on this tree: the Chaitin ratio is still a loss**,
so that verdict is not an artifact of the pre-step-5 allocator. 478 lit pass, and
`--check` goes from 12 regressed rows to **35**, with **88** regressed fuzz rows
against 0 on `bench`. Three attempts now, so treat "prefer cheap ones" as closed
and look for something that is neither length nor length-over-uses.

**Two more probes on the pass in front of it, both measured after the fold and
both rejected:**

- **Gate `insert_early_barrier_spills` on pressure it measures itself.** It has no
  pressure input at all today: it spills any GPR barrier result whose consumer is
  two or more barrier groups away, and on
  `regalloc/array_spill_frame_corruption.c` it owns 6 of the 9 slots, each stored
  once and reloaded once. Gating it is **structurally blocked, not a tuning
  problem**: the pass runs before `populate_effectful_operands` and before global
  liveness exists, so it cannot see a block's live-out, which is most of its
  pressure. Counting the barrier operands `vreg_to_arg_of_barrier` already names,
  and correcting `<= budget` to `< budget` for the def-counting the allocator
  does, both failed to close the gap, and the gate cost `args` seed 3 its compile.
  Moving the pass after global liveness means renaming barrier results *after*
  populate has attached them -- the second rename layer the pass exists to avoid.
- **Delete the pass outright.** All 478 lit pass and the generated corpus gets
  **better** in aggregate -- spills 53503 -> 52426 and instructions 316613 ->
  314452 over 179 changed rows -- but `args` seed 3 stops compiling, and
  `array_spill_frame_corruption.c` only improves from +60% to +55%, because the
  splitter's 3 slots are what dominate it and one is reloaded 23 times. So
  early-barrier is the smaller half of that program's cost and the victim choice
  is the larger one, which is the same conclusion from the other side.

  **Deleted since** (`docs/MEASURED.md`, "Early-barrier spills deleted"): with
  the `-O1` allocator's spill loop in place, `args` seed 3 compiles without the
  pass, every gate passes, and `struct_fields` ran 38.6% faster.

This is also the natural place for soundness gap 2 above: the merge-versus-liveness
check needs to sit inside whichever allocator survives.

---

## Step 7: `Op` is three enums wearing one hat -- DONE (`386d27b`, `7bceb93`)

89 variants in one enum became three: **`PureOp`** (36 generic IR ops),
**`MachOp`** (42 x86 instruction forms), **`PseudoOp`** (11 schedule-level
carriers for spill traffic, barrier liveness and terminator arguments). `Op` is a
three-way wrapper over them, and the partition was exact -- every variant fell in
one bucket with none left over.

**What it bought, which is the reason the step existed.** The set of generic IR
ops that must be lowered before extraction was enumerated **twice, 30 variants
each**, in `lower.rs` (which rejects them) and `egraph/cost.rs` (which prices them
at infinity). Both are now a single `Op::Pure(_)` arm. A new pure op cannot be
added to one list and forgotten in the other, because there are no lists.

**The two had already drifted, which was the argument for the step rather than a
prediction of it**, and the drift is now gone rather than documented. `cost.rs`
gave `Fcmp(OrdEq)` and `Fcmp(UnordNe)` a finite cost while `lower.rs` rejected
every `Fcmp`; what made that safe was a third site, `lower_block_pure_ops`,
lowering those two directly and bypassing isel entirely.

**The cause was that a pure op was being lowered directly**, so the fix is to stop
doing that rather than to describe it. `OrdEq` is ordered *and* equal
(`ZF=1 ∧ PF=0`) and `UnordNe` is unordered *or* not-equal (`ZF=0 ∨ PF=1`): two flag
tests each, so no single `setcc`/`jcc` encodes them and they cannot share the
`X86Ucomisd` node with the one-test codes -- hashconsing would give every
comparison of one operand pair a single class and lose the code. Carrying the code
on the node, `MachOp::X86UcomisdCc` / `X86UcomissCc`, keeps them distinct. Isel
now selects for them like any other op, `lower_op` lowers them like any other
machine op, the bypass in `lower_block_pure_ops` is deleted, and `cost.rs`'s arm
is an unconditional `Op::Pure(_) => INFINITY` **with no exception left**. The two
sites cannot disagree again because neither has anything to enumerate.

`has_no_result` moved to `PseudoOp::defines_no_value`, with `Op` delegating. Only
a pseudo can answer anything but `false`: a pure or machine op is an expression
and always names a value. The bugs this step was aimed at -- `TerminatorArgs`'s
phantom `dst` taking a colour, `BlockParam`'s marker position read as a def point
-- are all that predicate being consulted about something that was never a pseudo.

**Behaviour-neutral, and measured to be.** 925 unit, 478 lit at `BLITZ_VERIFY`
off/1/strict, 301 differential + `cc`, fuzz 30/30 on all three shapes, and **892
codesize rows with zero changed** -- every byte of emitted code identical.

The ~1630 call sites were rewritten with `perl` recursive balanced-delimiter
matching rather than by hand. That is safe here in a way it would not be for
deleting code: a misplaced paren is a compile error, not a silent truncation.

### The `BlockParam` question, answered: it cannot leave the e-graph

This document asked whether `Op::BlockParam` could be deleted once the CFG named
both ends of every phi by VReg, which would take `block_param_map`,
`block_param_classes` and `rewrite_block_params` with it.

**It cannot, and the reason is not the three consumers this document listed.** A
`BlockParam` class is *consumed as a child by ordinary expressions*. On a loop as
small as `for (i = 0; i < 10; i++) s = s + i * 2`, the parameter class `v4` is an
operand of `x86_cmp_imm`, `x86_add` and `x86_lea3`. The node is the e-graph's
representation of an opaque value produced at block entry, and every expression
over a loop-carried variable depends on it.

So deleting it would mean introducing some other opaque leaf for expressions to
point at -- a rename, not a removal. "One e-class is one expression, not one
value" stays a hazard the pipeline has to remember, and the guards that exist for
it (`split`'s refusal to route a parameter group spanning two blocks, step 5c)
are the mitigation rather than a workaround for something removable.


## State after the roadmap: every step is done

Gates: 934 unit, 478 lit at `BLITZ_VERIFY` off/1/strict, 301 differential + `cc`,
and 0 machine-verifier violations over 180 generated program-levels. Code quality
has a baseline too: `bash tests/run_codesize.sh --check`, 892 rows.

**Every step is done: 0, 1, 2, 3, 3b, 4, 5, 5b, 5c, 6 and 7.** What each measured
is in its own notes above, including the predictions that were stated first and
the ones that were wrong. What outlived the roadmap is not refactoring: the
splitter's victim heuristic moved to `ROADMAP.md` P3, and the open miscompiles
are in its Known bugs.

Generated corpus at 30 seeds a shape: **`mixed` 30/30, `args` 30/30,
`pressure` 30/30** -- every generated program compiles and prints what the
generator predicted. **Steps 2, 3, 3b and 4 moved none of
them; step 5 moved `args` from 14/15 to 15/15, and step 5b moved `pressure` from
14/30 to 28/30.** Both the terminator shape this document has tracked since
step 1 and the shape-A residue after it are closed.

The 60-seed figures this section quoted before steps 1 and 2, for comparison:

| shape | passing | failures |
| --- | --- | --- |
| `mixed` | 58/60 | 2, both `-O0` |
| `args` | 53/60 | 8, mostly `-O0` |
| `pressure` | 24/60 | 36, **all** `-O1` |

**Nothing at 30 seeds a shape fails any more**, of either kind. That is a
statement about the corpus, and it does not survive widening it: at 200 seeds
`mixed` is 191/200 and `args` 183/200, with **8 wrong-value programs and 16
capacity failures** between them. Steps 5 and 5c moved the number they were
judged against -- `pressure` was 14/30 before them -- but neither closed the
shape, and the 30-seed run reports its own width back as a pass. Reproducers are
in `~/.cache/blitz-fuzz-fails/`, unreduced. `ROADMAP.md`'s Known bugs has the
seed lists.

Redundant block parameters, `tests/fuzz/count_trivial_phis.py`:

| program | parameters | redundant |
| --- | --- | --- |
| `pressure` seed 22 -O1 | 97 | 88 (90%) |
| `pressure` seed 5 -O1 | 197 | 186 (94%) |
| `pressure` seed 7 -O1 | 85 | 79 (92%) |
| `mixed` seed 58 -O1 | 133 | 120 (90%) |
| `regalloc/coalesce_pair_from_schedule.c` -O0 | 247 | 212 (85%) |

On `pressure` seed 22 the loop header carries 28 parameters of which **4** are real,
and block 20 carries 28 of which **none** — a single-predecessor pass-through block
whose incoming edge is the 28-argument terminator that stalls the splitter.

## Cleanup: the per-pass flags were a debug facility wearing product clothes -- DONE

Seven `--enable-X` / `--disable-X` pairs mirrored the seven `enable_*` fields on
`CompileOptions` one-for-one, while the `-O` levels are what actually configure the
pipeline. So the flags added no configuration the levels did not already express;
what they added was the ability to deviate from a level, and **that ability earned
its keep** -- bisecting the pass set is `CLAUDE.md`'s fifth debugging technique and
the cheapest attribution tool in a backend whose main hazard is wrong code.

Two things about the shape were wrong, and both are fixed:

- **The reachable configuration space was 2^7 and the tested one was 2.** The
  answer was never to test more of it: `-O0` and `-O1` are the supported
  configurations, and a pipeline reached only by a hand-picked combination of
  toggles is not one this compiler claims to compile correctly. Gating 128
  pipelines would multiply a battery that is run between every single change,
  which is what makes one-change-at-a-time affordable.
- **It was seven independent dials with no derived default**, the inverse of this
  project's own rule.

**`BLITZ_PASSES` replaces all fourteen flags.** Signed deltas against whatever the
level configured -- `BLITZ_PASSES=-licm`, `BLITZ_PASSES=+inlining,-dse` -- so the
default is derived and there is one dial. Both directions are needed and a
disable-only list could not express half of them: `-O0 +inlining` is as much a
bisection step as `-O1 -licm`. It lives in the environment beside `BLITZ_DEBUG`
and `BLITZ_VERIFY`, which is what makes deviating from a level look like reaching
for a debugger rather than choosing a build configuration. An unknown pass name is
a hard error, because a typo that quietly changed nothing would attribute a bug to
the wrong pass.

The shipped CLI surface is now exactly `{-O0, -O1}`.

Lit tests that need a deviation say `// PASSES: -inlining`; the runner exports it
for that test alone. Nine did. The other six passed `--enable-licm` for a pass
already on at `-O1`, which is the level `run_tests.sh` compiles at -- they asked
for something already true and simply lost the flag.

`--enable-phi-simplify` was a different animal in the same cage, a feature gate on
an unfinished pass. Step 2 removed it with `phi_simplify.rs`.


## Not part of this roadmap

- ~~**A benchmark harness**~~ — **moved in.** It was written here as "worth having and
  not a prerequisite… becomes the binding constraint once steps 1-5 are done", on the
  grounds that every step is judged by correctness plus capacity. That holds for steps
  1, 3, 3b and 4, which change no behaviour or only delete. It does **not** hold for
  step 2: its tier 2 is a cost decision, recompute here versus copy there, and no
  existing gate can referee it. See "This step needs a code-quality metric" under the
  step 2 notes. ROADMAP P0-Measurement is therefore a prerequisite of step 2, not a
  follow-on to step 5.
- **Redo the constant-remat pass.** Unblocked by step 4, and the next quality lever
  after step 2. It failed twice on the seam step 4 removes, never on its policy.
- **Shape A** (`gpr_overshoot=1`, mostly `-O0`, ~8 pairs): real pressure at a call
  with twelve argument operands, where the splitter's overshoot marches forward two
  instructions per round. Step 5 turns it into spill code. Diagnosis in
  item 10 at the end of this document.
- File sizes. `compile/tests.rs` (3751 lines), `compile/mod.rs` (2043),
  `egraph/algebraic.rs` (2289) are untidy with no evidence of harm, and a rule set
  being long is fine.

## From the terminator-arguments work

The two parts of that work's notes this record cites, kept when the notes went.

### Item 10: The remaining 46 failing pairs, all capacity

`mixed` 58/60, `args` 53/60, `pressure` 24/60 with the release build. All 46
failing pairs are `register pressure overshoot` -- **not one wrong-value failure on
any shape**, which the corpus has never shown before. `tests/fuzz/findings/` is
empty. Do not widen the generator past 60 seeds until these are fixed.

They come in two shapes, and the split is by level:

**Shape A -- `gpr_overshoot=1`, mostly at `-O0`** (8 pairs: `args` 3, 31, 45, 49,
51, 60; `mixed` 24, 57). The smallest is `args` seed 3 at 79 lines. The splitter
does *not* stall: it finds the overshoot and acts, and the overshoot **marches
forward two instructions per round** -- `[169] → [171] → [173] → [175]` -- with the
same victim every time, until the round limit. Each round cross-block-spills that
victim to a *fresh slot*, so one value ends up with four slots and four stores.
The peak instruction is a call with twelve argument operands, so most of what is
live there cannot move.

**Shape B -- `gpr_chromatic` 16-18 against 14, all at `-O1`** (36 pairs, the whole
`pressure` shape; `-O0` is 60/60 there). The splitter *stalls*:
`excess=1 with no eligible victim`, and every candidate is a `SpillLoad` it
inserted itself, in a run of them immediately before a `TerminatorArgs` carrying 28
arguments. Spill-everything-then-reload-everything recreates the clique one
instruction later.

For shape B the relief mechanism exists and is blocked. The 28-argument edge feeds
a **single-predecessor** block, and 16 of that block's 28 parameters have no
`BlockParam` marker at all: linearization's middle branch skips a parameter whose
class is already emitted when the block has one predecessor, because the class map
names the value everywhere at that point. `detect_blockparam_slot_routing` finds
parameters through `find_block_param_vreg`, which needs a marker, so those 16 GPR
parameters are **invisible to routing** and nothing can relieve them. Blocks whose
parameters all have markers (b1, b7 in `pressure` seed 22) get 17 routed each.

**The answer is neither of the two mechanisms below: it is to stop creating the
parameters.** Measured with `tests/fuzz/count_trivial_phis.py`, which reads
`--emit-ir` and needs no compiler change:

| program | block parameters | redundant |
| --- | --- | --- |
| `pressure` seed 22 -O1 | 97 | 88 (90%) |
| `pressure` seed 5 -O1 | 197 | 186 (94%) |
| `pressure` seed 7 -O1 | 85 | 79 (92%) |
| `mixed` seed 58 -O1 | 133 | 120 (90%) |
| seed 18 (the 235-line lit test) -O0 | 247 | 212 (85%) |

Per block on seed 22: the loop header carries 28 parameters of which **4** are real,
block 7 carries 28 of which 3, and block 20 carries 28 of which **none** -- it is a
single-predecessor pass-through block whose entire parameter list is redundant, and
its incoming edge is the 28-argument terminator that stalls the splitter.

A block parameter is a phi, and `phi(x, ..., x) -> x` with self-references ignored is
Braun et al.'s `tryRemoveTrivialPhi` -- the step `read_variable` never had. It creates
a parameter before recursing, to break loop cycles, and keeps it whatever the operands
turn out to be. The self-reference rule is what reaches loops: a value carried around
a loop and never reassigned is `p = phi(p_init, p)`, whose operands reduce to
`{p_init}`.

This is the code-quality answer and not merely the capacity answer. Each removed
parameter removes a register-to-register copy per incoming edge per iteration, a place
in the parameter clique, and -- where the splitter had routed it -- a store and a
reload per iteration for a value nothing reads. It is a canonicalization: LICM, DCE,
coalescing and the splitter all get simpler input, and it *removes* special cases
(the `value_defs` guard, the `block_param_vregs` backup, the marker-less parameter
case) rather than adding another mechanism. Both of the mechanisms below are ways of
coping with parameters that should not exist, and the first would make code quality
*worse*: it adds a real copy per pass-through parameter.

**Started, behind `--enable-phi-simplify`, off by default** (`src/compile/phi_simplify.rs`,
`02be4ae`). What is not yet right, and it is the whole difficulty: **one e-class is one
*expression*, not one value.** Two predecessors computing the same expression share a
class while each emits it into a register of its own, which is exactly what the phi
reconciles; removing it leaves the block reading a register only one path wrote, and
the machine verifier says so -- "reads XMM8 on a path where nothing writes it". Adding
the sound dominance condition (every supplying predecessor dominates the block) is too
strong to win anything -- seed 22 returns to `gpr_overshoot=4` -- and two programs still
come out wrong at -O1 with both verifiers silent, so dominance is not sufficient
either. The condition has to express "the value is in one register on every path that
reaches this block", which is a fact about the *extraction*, not the CFG. Likely
shapes: remove the parameter only where the class is not re-emitted per block
(`class_emitted_in` and the per-block snapshots already track that), or run the pass
after extraction and pay for rebuilding everything keyed on parameter index.

`EGraph::rewrite_block_params` is done and is the reusable half: it renumbers
`BlockParam` nodes in one pass over a drained memo, because the new index of a
surviving parameter is usually the old index of a removed one and any incremental
rewrite collides.

The two mechanisms that cope instead, kept for the record:

- **Mint a real parameter for every position** so slot routing sees all of them. The
  "principled alternative" the `aa91e96` note records. Adds a copy per pass-through
  parameter, so it is the wrong direction for code quality.
- **Drop the terminator operand where the argument's class equals the parameter's
  class**, and stop treating that VReg as a parameter for liveness. Subsumed by
  removing the parameter outright, which is the same idea done in the IR.

### Ruled out — do not repeat

- **A better colouring order for the `gpr_overshoot=1` shape.** The over-budget
  report names a clique of 8 against a budget of 14, which reads as a colouring
  artefact and is not one: reverse MCS, descending degree, and a full
  Chaitin-Briggs simplify/select (remove below-budget nodes first, take the widest
  optimistically when none is left, colour in reverse) all need exactly 15 colours
  on `args` seed 3. The clique in that report is a greedy lower bound, not the
  maximum. The splitter had already *measured* `gpr=15` at that point and acted on
  it, so the constraint is which victim it picks, not how the graph is coloured.
- **Blocking a victim the splitter already spilled in an earlier round.** One value
  getting four slots and four stores across four rounds looks like pure waste and
  is not: each round's schedule has the earlier round's uses rewritten to reloads,
  so re-spilling the original spills a different remaining part of its range.
  Seeding `planned_victims` from the previous rounds made the corpus *worse*
  (`args` seed 3 overshoot 1 → 3, `mixed` seed 24 1 → 2) while helping one
  `pressure` seed. Reverted.

- **Modelling a block's parameters as live from block entry in the allocator's own
  liveness** (`regalloc/liveness.rs`), which is how the first attempt at this did
  it, together with the splitter's `compute_local_liveness`. Extending the ranges
  the allocator spills against forces real spill code: a net loss on the corpus,
  36 → 33, with a new pressure failure and a *behaviour* regression where `-O0`
  and `-O1` disagreed. Modelling it in the splitter's measurement and the
  interference graph *only* is what worked (`b5c0667`, item 1).
- Excluding slot-spilled or splitter-truncated VRegs from coalescing (two earlier
  attempts, both reverted). Conservative coalescing is a different mechanism and
  is what actually helped.
- **A slot-owner verifier** ("two values stored into one slot"). Sound but
  vacuous: the splitter allocates a slot per victim and every slot in the program
  that needed the check is stored exactly once.
- **Widening `add_call_precolors_for_block`'s `call_count == 1` guard** so every
  call result is pinned to the ABI return register. Two results pinned to one
  register collide whenever their ranges overlap; copying the result out is the
  fix, not pinning it.

