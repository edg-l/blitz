# Measured and closed

Everything tried in blitz and closed, with what it measured: the wins and the
losses. This is a lookup, not reading: find the topic below before trying something,
and add an entry when something is settled. An entry is a decision with its evidence.
Reopen one only with a new measurement that beats it, and check first that the code it
measured still exists: names in older entries may be gone. Open work is in
`docs/WORKING-NOTES.md`.

**What the processor does that no manual says**

The details that decide a loop once its instructions are right. All seen on Zen 4 or Zen 3; look here first
when a loop is slower than its instructions explain, and add to it.

- The unit an operation runs on seems to follow from its position in the group it arrives in, so moving one
  independent instruction took a loop from 3.73 cycles a round to 2.08: [The same instructions in another order: 3.73 or 2.08 cycles a round](#the-same-instructions-in-another-order-373-or-208-cycles-a-round)
- A value just stored reaches a plain `mov` in about a cycle, and an `add` that reads memory in about 8: [A global's address inside its access, and what folding a load costs](#a-globals-address-inside-its-access-and-what-folding-a-load-costs)
- Vector registers have no such shortcut, so a float operation loses nothing by reading memory: [A scalar float operation takes its load, an integer one does not](#a-scalar-float-operation-takes-its-load-an-integer-one-does-not)
- The same bytes run 113 or 152 Mcycles by where in a 64-byte line they start, when a branch depends on data. `tests/placement.py`
  tells that from slower code: [Where a function starts in its line](#where-a-function-starts-in-its-line-30-by-what-the-branch-predictor-can-tell-apart)
- A redundant `test` made a loop 7% faster, and a `nop` in its place did not: [A masked value compared with zero](#a-masked-value-compared-with-zero-is-one-test-15-on-sqlite-and-7-lost-on-hash_mix)
- Dropping one instruction can make a loop slower, through how the rest fall into groups: [A memory update as one instruction, and why a load alone is not folded](#a-memory-update-as-one-instruction-and-why-a-load-alone-is-not-folded)
- A loop of about 20 bytes that straddles two 64-byte lines runs 13% to 17% slower than in one, and more than 8 branches in a
  line push a loop out of the op cache (`emit::align`): [Aligning loop headers to 32 or 64 bytes](#aligning-loop-headers-to-32-or-64-bytes)
- Four arithmetic operations leave in one cycle and a fifth waits for the next, so one redundant `movzx` took a
  byte-compare loop from 1 cycle a round to 2: [A step added in four parts hid the counter](#a-step-added-in-four-parts-hid-the-counter-102-on-struct_fields)
- Removing one register copy took a loop from 4.02 cycles a round to 5.99, and three `nop`s took it back: [Reading and writing decimal numbers: 5% on `read_numbers`, and a copy worth keeping](#reading-and-writing-decimal-numbers-5-on-read_numbers-and-a-copy-worth-keeping)
- A loop of six operations keeps the grouping it was entered with, so the code before it decides its speed: [Six operations a round remember how the loop was entered: 1.12 or 1.33 cycles](#six-operations-a-round-remember-how-the-loop-was-entered-112-or-133-cycles)
- Two copies cost nothing apart and 17% together, where the second is one more than the loop's groups hold: [An index costs no instruction: 15% on `histogram`, 7% on three others](#an-index-costs-no-instruction-15-on-histogram-7-on-three-others)
- A run of compares over 4096 repeating cases was predicted perfectly and one jump through a table was not: 6.6 or
  23.5 cycles a round: [Jump tables](#jump-tables-and-what-a-switch-shares-36-on-lua)
- `movss` between two registers is no copy to the processor: it keeps the upper lanes, so it waits for the last write of its
  destination: [A float copy that waits for its destination](#a-float-copy-that-waits-for-its-destination-5-on-minimp3-17-on-kissfft-with-one-sincos)
- A register copy costs no unit and no latency, only its place among the instructions: [A two-address cost model](#a-two-address-cost-model)

**Finding bugs**

- [Stressing the compiler finds old bugs that ordinary programs miss](#stressing-the-compiler-finds-old-bugs-that-ordinary-programs-miss)

**E-graph, rules and cost**

- [64-bit integers beside 32-bit ones: 3.8% on `hash_table`](#64-bit-integers-beside-32-bit-ones-38-on-hash_table)
- [What separates the outside programs from gcc: the stack](#what-separates-the-outside-programs-from-gcc-the-stack)
- [An interpreter's dispatch had every register free: quickjs -4%](#an-interpreters-dispatch-had-every-register-free-quickjs--4)
- [A field reached from its struct in every block, and a `movzx` on a chain: 1.1% on 18 programs](#a-field-reached-from-its-struct-in-every-block-and-a-movzx-on-a-chain-11-on-18-programs)
- [The word `inline`: 4% on `lodepng`, 1% on three others](#the-word-inline-4-on-lodepng-1-on-three-others)
- [A value that ways into a join leave in a slot: worth nothing](#a-value-that-ways-into-a-join-leave-in-a-slot-worth-nothing)
- [No queue is fuller than gcc's: extra instructions go with the gap, and no kind of them explains it](#no-queue-is-fuller-than-gccs-extra-instructions-go-with-the-gap-and-no-kind-of-them-explains-it)
- [Multiplications that wait keep everything else out: monocypher -7.5%](#multiplications-that-wait-keep-everything-else-out-monocypher--75)
- [The bits of a float went through memory: wren -1%, quickjs nothing](#the-bits-of-a-float-went-through-memory-wren--1-quickjs-nothing)
- [A spill store costs nothing: 20% fewer stores in quickjs, no cycles](#a-spill-store-costs-nothing-20-fewer-stores-in-quickjs-no-cycles)
- [Pieces of a stored value: 2.8% over the outside programs, 27% in qbe](#pieces-of-a-stored-value-28-over-the-outside-programs-27-in-qbe)
- [What the extra instructions are, and why the stack is not the rest of it](#what-the-extra-instructions-are-and-why-the-stack-is-not-the-rest-of-it)
- [A float copy that waits for its destination: 5% on `minimp3`, 17% on `kissfft` with one `sincos`](#a-float-copy-that-waits-for-its-destination-5-on-minimp3-17-on-kissfft-with-one-sincos)
- [A helper in a cycle of calls was never inlined: 11% on `quickjs`](#a-helper-in-a-cycle-of-calls-was-never-inlined-11-on-quickjs)
- [One round apart, and a third of `tweetnacl` with it](#one-round-apart-and-a-third-of-tweetnacl-with-it)
- [Loads that a loop repeats: 9% on `tweetnacl`, 2% on `coremark`](#loads-that-a-loop-repeats-9-on-tweetnacl-2-on-coremark)
- [The inliner stopped at 100 calls: 12% on `monocypher`, 4% on `quickjs`](#the-inliner-stopped-at-100-calls-12-on-monocypher-4-on-quickjs)
- [A vector loop of one round is straight code: 19% on `minimp3`](#a-vector-loop-of-one-round-is-straight-code-19-on-minimp3)
- [Registers left over after allocation: 2.2% over the outside programs, 7% in zlib and zstd](#registers-left-over-after-allocation-22-over-the-outside-programs-7-in-zlib-and-zstd)
- [Loops that clear or copy as `memset` and `memmove`: worth nothing on average](#loops-that-clear-or-copy-as-memset-and-memmove-worth-nothing-on-average)
- [A masked value compared with zero is one `test`: 1.5% on `sqlite`, and 7% lost on `hash_mix`](#a-masked-value-compared-with-zero-is-one-test-15-on-sqlite-and-7-lost-on-hash_mix)
- [`hash_mix`: the same instructions in 6.1 or 7.3 cycles](#hash_mix-the-same-instructions-in-61-or-73-cycles)
- [What `sieve` still pays: an index extended every round](#what-sieve-still-pays-an-index-extended-every-round)
- [Integers to floats takes both halves of the vector](#integers-to-floats-takes-both-halves-of-the-vector)
- [An address the counter indexes: 4% on `big_multiply`, and what `inc` before `shr` costs](#an-address-the-counter-indexes-4-on-big_multiply-and-what-inc-before-shr-costs)
- [An index costs no instruction: 15% on `histogram`, 7% on three others](#an-index-costs-no-instruction-15-on-histogram-7-on-three-others)
- [A copy taken out of every reader, and why only extensions are](#a-copy-taken-out-of-every-reader-and-why-only-extensions-are)
- [Reading and writing decimal numbers: 5% on `read_numbers`, and a copy worth keeping](#reading-and-writing-decimal-numbers-5-on-read_numbers-and-a-copy-worth-keeping)
- [Division by a constant: 12.8% on `struct_fields`](#division-by-a-constant-128-on-struct_fields)
- [Upper bounds beside the known bits, and a swap worth 6.5%](#upper-bounds-beside-the-known-bits-and-a-swap-worth-65)
- [Conversions of a constant, folded as the IR is built](#conversions-of-a-constant-folded-as-the-ir-is-built)
- [A two-address cost model](#a-two-address-cost-model)
- [A cost model that can see a constant being materialized](#a-cost-model-that-can-see-a-constant-being-materialized)
- [A constant multiply had no immediate form](#a-constant-multiply-had-no-immediate-form)
- [Dominance-scoped elaboration](#dominance-scoped-elaboration)
- [`setcc` arithmetic for a select of two constants](#setcc-arithmetic-for-a-select-of-two-constants)
- [`movzx` for `x & 255` and `x & 65535`](#movzx-for-x--255-and-x--65535)
- [A loop index proved non-negative, and a price near zero](#a-loop-index-proved-non-negative-and-a-price-near-zero)
- [A multiply on the slow chain, shortened after allocation](#a-multiply-on-the-slow-chain-shortened-after-allocation)
- [Joining a block with the only one it leads to: x0.977 over the 40 kernels](#joining-a-block-with-the-only-one-it-leads-to-x0977-over-the-40-kernels)
- [A byte out of a wider value, in 16-bit lanes: `blend_pixels` 7 times faster](#a-byte-out-of-a-wider-value-in-16-bit-lanes-blend_pixels-7-times-faster)
- [Ordering a block from its end: 24% fewer spills and 2.5% fewer cycles](#ordering-a-block-from-its-end-24-fewer-spills-and-25-fewer-cycles)
- [Better forms and better orders, searched: 2% together](#better-forms-and-better-orders-searched-2-together)
- [Distribution and reassociation rules](#distribution-and-reassociation-rules)
- [Saturating the e-graph](#saturating-the-e-graph)
- [A total masked where it is read: 5.9%](#a-total-masked-where-it-is-read-59)

**Loops**

- [The previous round's value added last: 31% on `nested_carried`, 35% on a vector sum](#the-previous-rounds-value-added-last-31-on-nested_carried-35-on-a-vector-sum)
- [A step added in four parts hid the counter: 10.2% on `struct_fields`](#a-step-added-in-four-parts-hid-the-counter-102-on-struct_fields)
- [A multiple of the counter as a running sum](#a-multiple-of-the-counter-as-a-running-sum)
- [`transpose`'s column walk against clang: the jump is the gap](#transposes-column-walk-against-clang-the-jump-is-the-gap)
- [A preheader with one entry passes its values through](#a-preheader-with-one-entry-passes-its-values-through)
- [Loop strength reduction](#loop-strength-reduction)
- [A stored value carried to the next iteration's load](#a-stored-value-carried-to-the-next-iterations-load)
- [SCCP](#sccp)
- [Inner-loop parameters that only forward the outer loop's](#inner-loop-parameters-that-only-forward-the-outer-loops)
- [Loop specialization by state](#loop-specialization-by-state)
- [A short outer loop unrolled for its stride](#a-short-outer-loop-unrolled-for-its-stride)
- [A short inner loop unrolled away](#a-short-inner-loop-unrolled-away)
- [Vector bodies copied behind one test](#vector-bodies-copied-behind-one-test)
- [Strides no shuffle covers, gathered](#strides-no-shuffle-covers-gathered)
- [Weighting class placement by loop depth](#weighting-class-placement-by-loop-depth)

**Vectorizer**

- [Loops whose length is known only at run time](#loops-whose-length-is-known-only-at-run-time)
- [The largest and the smallest element: 2.2 times](#the-largest-and-the-smallest-element-22-times)
- [Floats in lanes: 3.5 times on `particles`](#floats-in-lanes-35-times-on-particles)
- [A CRC's bit loop from two small tables: 2.2 times](#a-crcs-bit-loop-from-two-small-tables-22-times)
- [A CRC step that carries its byte: 28.5% of CoreMark](#a-crc-step-that-carries-its-byte-285-of-coremark)
- [A total kept behind a pointer: 7.7% of CoreMark, 4 times for doubles](#a-total-kept-behind-a-pointer-77-of-coremark-4-times-for-doubles)
- [Unsigned counters and `!=` tests](#unsigned-counters-and--tests)
- [Pointers that may overlap](#pointers-that-may-overlap)
- [Outer-loop vectorization](#outer-loop-vectorization)
- [A 32-bit lane multiply from `pmuludq`](#a-32-bit-lane-multiply-from-pmuludq)
- [Branches in a vectorized body, as masks: 7.6%](#branches-in-a-vectorized-body-as-masks-76)
- [Stores in the arms of a branch: 4 times](#stores-in-the-arms-of-a-branch-4-times)
- [Records: interleaved loads and stores](#records-interleaved-loads-and-stores)
- [Reductions over add, and, or, xor, and masked steps](#reductions-over-add-and-or-xor-and-masked-steps)
- [Vectorizer legality as one dependence rule](#vectorizer-legality-as-one-dependence-rule)
- [Vectorized init loops, and loop placement in real lines](#vectorized-init-loops-and-loop-placement-in-real-lines)

**Branches and if-conversion**

- [Two flaws the new kernels showed](#two-flaws-the-new-kernels-showed)
- [If-conversion's speculation budget](#if-conversions-speculation-budget)
- [If-conversion of value-only branches](#if-conversion-of-value-only-branches)
- [A branch on a materialized condition](#a-branch-on-a-materialized-condition)
- [`&&` and `||` in a condition are branches, not a value](#-and--in-a-condition-are-branches-not-a-value)
- [Both children loaded and one picked: 14% to 62% on a search tree](#both-children-loaded-and-one-picked-14-to-62-on-a-search-tree)
- [A speculation budget of 2, once `cmov` stopped costing copies](#a-speculation-budget-of-2-once-cmov-stopped-costing-copies)
- [Jump tables, and what a `switch` shares: 36% on Lua](#jump-tables-and-what-a-switch-shares-36-on-lua)

**Layout and alignment**

- [Loop pads decided one loop at a time](#loop-pads-decided-one-loop-at-a-time)
- [A counter is worth removing when only encodable addresses keep it](#a-counter-is-worth-removing-when-only-encodable-addresses-keep-it)
- [Where the trace goes when it runs out](#where-the-trace-goes-when-it-runs-out)
- [The layout trace ranked a loop's exit above its body](#the-layout-trace-ranked-a-loops-exit-above-its-body)
- [Loop rotation](#loop-rotation)
- [Loop bodies were laid out where dominance put them](#loop-bodies-were-laid-out-where-dominance-put-them)
- [Loop headers were aligned by accident](#loop-headers-were-aligned-by-accident)
- [Aligning loop headers to 32 or 64 bytes](#aligning-loop-headers-to-32-or-64-bytes)
- [Several vectors a round in a loop of unknown length: 45% on `min_max`](#several-vectors-a-round-in-a-loop-of-unknown-length-45-on-min_max)
- [The position of the largest, in lanes: 67% on `best_position`](#the-position-of-the-largest-in-lanes-67-on-best_position)
- [Four pointers that step alike are one pointer: 14% on `heat_grid`](#four-pointers-that-step-alike-are-one-pointer-14-on-heat_grid)
- [Two vectors that share a load, and what stood in the way: 12% on `heat_grid`](#two-vectors-that-share-a-load-and-what-stood-in-the-way-12-on-heat_grid)
- [A search that leaves early runs one round a cycle: `early_exit`](#a-search-that-leaves-early-runs-one-round-a-cycle-early_exit)
- [Return-tail duplication](#return-tail-duplication)

**Registers, spills and copies**

- [`imul` was missing from the operand tables](#imul-was-missing-from-the-operand-tables)
- [A loop's next index, computed after the last read of the old one](#a-loops-next-index-computed-after-the-last-read-of-the-old-one)
- [Early-barrier spills deleted](#early-barrier-spills-deleted)
- [Two-address results coalesced with their operand](#two-address-results-coalesced-with-their-operand)
- [Slot routing ranked by cost, not by count](#slot-routing-ranked-by-cost-not-by-count)
- [Register copies in loops: sorted, and not a cycle cost](#register-copies-in-loops-sorted-and-not-a-cycle-cost)
- [Reload reuse](#reload-reuse)
- [Belady's rule for the spill victim](#beladys-rule-for-the-spill-victim)
- [Which values leave the registers at a call](#which-values-leave-the-registers-at-a-call)
- [Correcting LICM's pressure estimate](#correcting-licms-pressure-estimate)
- [Exempting the rematerializable classes from the placement threshold](#exempting-the-rematerializable-classes-from-the-placement-threshold)
- [The last capacity failure](#the-last-capacity-failure)
- [The allocator's liveness disagrees with the emitted code's](#the-allocators-liveness-disagrees-with-the-emitted-codes)
- [`goto *` in Lua, and ten instructions too many for every opcode](#goto--in-lua-and-ten-instructions-too-many-for-every-opcode)
- [A spilled block parameter gets the slot itself: 1% to 2% on six outside programs](#a-spilled-block-parameter-gets-the-slot-itself-1-to-2-on-six-outside-programs)
- [Where a function starts in its line: 30%, by what the branch predictor can tell apart](#where-a-function-starts-in-its-line-30-by-what-the-branch-predictor-can-tell-apart)
- [`popcnt`, `lzcnt`, BMI1 and BMI2](#popcnt-lzcnt-bmi1-and-bmi2)
- [SSE4.1, AVX2 and vectors of 32 bytes](#sse41-avx2-and-vectors-of-32-bytes)
- [A plan that does not colour, made again for fewer registers](#a-plan-that-does-not-colour-made-again-for-fewer-registers)
- [A register parameter held until the last parameter was loaded](#a-register-parameter-held-until-the-last-parameter-was-loaded)
- [Copies were a third of what blitz emitted](#copies-were-a-third-of-what-blitz-emitted)
- [Everything was live at a `ret`](#everything-was-live-at-a-ret)
- [The call-crossing budget counts the registers the allocator has](#the-call-crossing-budget-counts-the-registers-the-allocator-has)
- [Iterated coalescing](#iterated-coalescing)
- [What longer live ranges cost](#what-longer-live-ranges-cost)
- [A folded address took a register](#a-folded-address-took-a-register)
- [One block of 1000 statements](#one-block-of-1000-statements)
- [A function of 26,000 lines: 39 seconds to 3.5](#a-function-of-26000-lines-39-seconds-to-35)
- [Nine more passes that grew with the square of the program](#nine-more-passes-that-grew-with-the-square-of-the-program)
- [A float total on the stack because of a call after its loop: 3.8 times](#a-float-total-on-the-stack-because-of-a-call-after-its-loop-38-times)

**Memory, calls and frames**

- [A load repeated under a branch, forwarded](#a-load-repeated-under-a-branch-forwarded)
- [A memory update as one instruction, and why a load alone is not folded](#a-memory-update-as-one-instruction-and-why-a-load-alone-is-not-folded)
- [A global's address inside its access, and what folding a load costs](#a-globals-address-inside-its-access-and-what-folding-a-load-costs)
- [A pointer stepped by a value, not a constant](#a-pointer-stepped-by-a-value-not-a-constant)
- [A scalar SSE result merged into its register's old contents](#a-scalar-sse-result-merged-into-its-registers-old-contents)
- [Folding a stack slot into the addressing mode that reads it](#folding-a-stack-slot-into-the-addressing-mode-that-reads-it)
- [Tail call optimization](#tail-call-optimization)
- [A self tail call as a loop in the IR](#a-self-tail-call-as-a-loop-in-the-ir)
- [Functions that tail-call each other, as one loop: 36% on `tail_recursion`](#functions-that-tail-call-each-other-as-one-loop-36-on-tail_recursion)
- [A summing loop as a formula](#a-summing-loop-as-a-formula)
- [LICM leaves integer constants alone](#licm-leaves-integer-constants-alone)
- [Dead call elimination](#dead-call-elimination)
- [Dead instructions in the final stream](#dead-instructions-in-the-final-stream)
- [No stack adjustment without a returning call](#no-stack-adjustment-without-a-returning-call)
- [A register-pressure check on the inliner](#a-register-pressure-check-on-the-inliner)

**`-O0`, tests and tools**

- [Twelve kernels nobody tuned for: slower than gcc](#twelve-kernels-nobody-tuned-for-slower-than-gcc)
- [Finish the `-O0` allocator](#finish-the--o0-allocator)
- [What clang has that blitz has not: 45 builds of four programs](#what-clang-has-that-blitz-has-not-45-builds-of-four-programs)
- [Array loops hid four defects that every other gate passed](#array-loops-hid-four-defects-that-every-other-gate-passed)
- [Whole-function tables rebuilt per loop](#whole-function-tables-rebuilt-per-loop)
- [`-O0` compile time against `-O1`](#-o0-compile-time-against--o1)


## Stressing the compiler finds old bugs that ordinary programs miss

Six fixed bugs were put back one at a time and each compiler given the same 2,400 generated
programs, 400 of each shape.

| Search | Bugs found, of 6 | Failing compiles |
|---|---|---|
| Ordinary | 1 | 3 |
| `BLITZ_STRESS` | 5 | 18 |

The sixth, a rematerialized comparison that lost its type at `-O0`, neither found. `SWARM=1`
programs alone found 1 of 6 in 2 compiles and with stress 5 of 6 in 16, over the 2,087 seeds
that gave a program, so habits do not raise the rate for these bugs. They stay because
their first 900 programs held a bug the ordinary mix had not shown.

Limiting the registers the allocator itself may use does not work: values that calls pin to
fixed registers count against the limit, and most functions stop compiling for that reason
alone. Telling the splitter a wrong count works, too many as well as too few: only a count
above the real one brings out a spill loop that gives up early. The exception is a jump
that passes more values than there are registers. Only the splitter can relieve one, so it
always sees the real count there (`ClassBudget::for_block_params`).

## Upper bounds beside the known bits, and a swap worth 6.5%

`((i & 255) * 3 + s) & 1023` with `s <= 63` is at most 828, so the mask does
nothing, but known bits round 765 up to 1023 and lose that at the addition.
Each e-class now carries the largest unsigned value it can hold
(`EGraph::upper_bound`, `known_bits::bound`), and the bits above it join the known
zeros, so no rule changed. A loop counter's bound comes from its exit test and
includes the value the test fails on: `i` is 64 after `i < 64`.

```
transpose        -3.7%      matmul_rt  -0.4%     call_inlinable  +2.5%
-O1 instructions over the changed codesize rows  -1.08%, 18 better 1 worse
compile time     +0.9%
```

**`call_inlinable` lost with one instruction fewer, and the cause is order.** The
loop ends `inc r9d; add r8d,7; cmp r9d,1024`. Swapping the first two in the
binary, two independent instructions and no other byte changed, gives:

```
                 as scheduled   swapped     (perf stat, M cycles)
mask dropped     40.5           38.0        gcc 38.0
mask kept        39.7           39.4
```

So the dropped mask is worth 3.5% at equal order, and the order alone moves this
loop 6.5%. The mechanism is not established. Any comparison of instruction forms
under about 7% on a loop this tight has to hold the order fixed or try several.

## Conversions of a constant, folded as the IR is built

`long i; i + 1` held its step as `sext(iconst 1)`. Nothing folds that before the
rewrite, and the loop passes run before it, so no 64-bit counter was a counter:
strength reduction, the vectorizer and the index-range proof all skipped the
loop. `FunctionBuilder`'s `sext`, `zext` and `trunc` now return the constant.
An `int` array summed over a `long` counter vectorizes where it was scalar.

The `live` kernels count in `int` and moved within noise; `byte_copy` stores its
zero bytes as immediates and holds one register fewer. The `index` fuzz shape
draws `int`, `long` and `short` counters, since those loops had never reached the
passes before.

**Arithmetic on two constants is folded there too**, by the rule's own function
(`egraph::algebraic::fold_constants`). `-1` is written `0 - 1`, so every pass before the rewrite was blind to negative
constants: `v >= -1 && v < 5` stayed two compares, and a pointer stepped by `q++` was no counter. Over the size-tracked
programs that changed, -O1 code has 1.3% fewer instructions and 13% fewer reloads. Two flaws came out from behind it:

- Strength reduction made a second pointer beside one the program steps itself. An address that is a counter, or a
  constant past one, is no candidate now.
- `early_exit` lost 15%. Its `idx = -1` before a search became a constant on the edge that leaves the loop, and what a
  branch passes is computed before the branch: a `mov` every round for a value read once. Such an edge has a block of its
  own now (`compile::exit_edges`), and the kernel takes 4.1% fewer cycles than before the folding.

## A multiple of the counter as a running sum

`i * 7` read as a value cost `shl; sub`, a copy and their latency every
iteration. `lsr::reduce_multiples` carries it as a header parameter that steps
by 7. The parameter joins the multiple's e-class, so no use is rewritten: the two
are equal wherever the counter is defined, in wrapping arithmetic too.

```
float_convert    -9.7%        call_inlinable   -8.7%   (-9% by hand edit)
pointer_chase    -2.0%        early_exit       +1.1%
the other 11 changed kernels  within 0.7%
geomean over the 15 changed   -1.32%
compile time, big.c           +3.0%
```

Innermost loops only, and only multipliers that take more than one instruction:
a power of two is one shift and 3, 5 and 9 are one `lea`, so an `add` saves
nothing and costs a register. Each loop pays one or two set-up instructions
for it, which is the whole of the codesize increase.

## A load repeated under a branch, forwarded

Forwarding started every block with nothing known. `if (a[i] > 10) { sum = sum + a[i]; }`
kept its second load, and a load under a branch is what the vectorizer refuses. A block now
starts with what all its reachable predecessors end with (`compile/forward.rs`).

```
cycles                                  against before    against clang -O2
if (a[i] > 10) sum += a[i]                   -90%              x1.03
if (a[i] > 10 && a[i] < 50) sum += a[i]      -85%              x1.00
sum += the larger of a[i] and b[i]           -84%              x1.00
an else-if chain over a[i]                   -76%              x1.14
a[i] read again after the branch joins        -2%              x0.97
sort_search                                  -14%
```

`sort_search` and `histogram` are the kernels whose code changes, and `histogram` is within noise.
Compiling `big.c` takes 0.4% more instructions.

It runs twice. Before SCCP a counter threaded through a join is a parameter of its own, and
`a[i]` on the two sides of the join is two addresses. With one run, no program of 2,000
reached the join rule: three bugs planted in it changed no answer. With the second, each
is caught by 25 programs or more.


## A memory update as one instruction, and why a load alone is not folded

`emit::mem_fold` turns `mov r, [m]; add r, s; mov [m], r` into `add [m], s`
(also sub, and, or, xor, and an immediate `s`) on the final stream, where
register liveness proves `r` dead.

```
cycles      transpose -14.9%  histogram -2.0%  (9 rounds; the other 22
            kernels emit the same code)
code size   changed O1 rows: insts -3.90%, bytes -7.57%, none larger
```

This was `transpose`'s whole gap that a loop change could reach. `gcc -O2`
does not vectorize the 128-byte column walk either; its loop had 6 instructions
where blitz had 8. Patching the two instructions into the binary by hand gave
the number before any code was written, and leaving a `nop` in their place hid
three quarters of it.

The same pass also folded a load into the operation reading it
(`mov r, [m]; add d, r` to `add d, [m]`), and that half is out:

```
pointer_chase -6.8%  array_stride 0.0%  struct_fields 0.0%  matmul_rt +0.1%
nested_carried +2.9%  hash_mix +10.9%
```

`hash_mix` is not latency: a folded load on a dependence chain costs the same
as a split one in isolation. It is not alignment either: over 16 offsets of the
same loop, folded averages 7.65 cycles an iteration and split 7.14. One `nop`
added to the folded loop takes most of the loss back (+1.3% instead of +9.5%),
so it follows how the loop's op count falls into dispatch groups. Dropping one
op in about twenty is worth nothing on average and moves single kernels both
ways. Packed operations could not fold in any case: an SSE2 memory operand must
be 16-byte aligned.

A label no branch targets does not start a block in `verify::block_leaders`.
Every IR block binds one, and splitting there hid loads from the arithmetic
right after them.

## A pointer stepped by a value, not a constant

`b[k * n + j]` recomputed `k * n`, the sum and its sign extension every round, because
`compile::lsr` took constant steps only. It now carries a pointer stepped by `n * 4`.
Zen 4, millions of cycles:

| loop | before | after | gcc -O2 | clang -O2 |
|---|---|---|---|---|
| 24x24 matrix product, size an argument, vectorized | 51.1 | 41.5 | 68.1 | 47.4 |
| one column, scalar | 212.2 | 163.0 | 155.6 | 187.9 |
| `s ^ (k * m)`, the product as a value | 181.0 | 152.3 | 157.3 | 123.0 |

Products of size 2 to 8 gained between nothing and 7%. No `live` kernel changed: their
sizes are constants once inlined. The step is hoisted without its scale, since the `lea` that
advances the pointer reads the unscaled index; hoisting `n * 4` left a `movsxd` in the loop.

A 32-bit `k * n` may wrap, so the pointer is right only if neighbouring rounds both touch the
object. An access under an `if` keeps its multiply, as a running sum of the 32-bit product,
which is exact: 77.8 to 76.0, where gcc has 55.7.

## A global's address inside its access, and what folding a load costs

`mov rcx, [rip+x]` in place of `lea r8, [rip+x]; mov rcx, [r8]` was worth nothing on Zen 4: 420.9M
cycles against 420.9M for a random number generator whose state is a global, called 60M times.
The same with a counter in place, `add qword [rip+n], 1`, was 421.9M. It saves a `lea` and a
register, so it is a matter of size. No kernel in `live` or `bench` has a global. Not built.

What did move cycles was the load. The generator is `state = state * K + C`, and gcc and clang
fold the load into the multiply:

| form | cycles |
|---|---|
| `imul rax, [state]`, as gcc and clang have it | 620M to 653M |
| `mov rcx, [state]; imul rax, rcx`, as blitz has it | 421M |

The processor hands a value just stored to a plain `mov` at almost no cost, and to an operation
that reads memory only after the usual forwarding delay. Through a pointer, `x = *p op K; *p =
x + 77` took 301M with the load apart, and folded 601M for `imul` and 489M for `add` and `xor`. So
"a load alone is not folded" is worth up to half the time of a chain through memory, and never
fold one that may read what the last round stored. An update in place, `xor [p], r`, was as fast
as the three instructions.

## Loops whose length is known only at run time

The vector loop runs while the counter is below `max(n, init) - (lanes - 1) * step`, computed
in the preheader. The `max` is needed: `n - 3` wraps for an `n` near the type's minimum.
TSC ticks over 4096 bytes, best of 3000 runs, on the Ryzen 5 5600:

```
                              before   after   gcc -O2   gcc -O3   clang -O2
s = (s + bytes[i]) & 65535      3255     245      6440      6440        3220
s = s + ints[i]                 3535     840      3325       840         490
s = s + a[i] * b[i] (2048)      2064    1050      1645      1085        1050
```

`live` has two loops of the shape, both in `state_machine`: -10.3%. The other 23 kernels have
constant bounds and are unchanged.

Three defects came out with it, each hidden because no generator made a runtime bound:

- A mask applied once on the way out of the vector loop changed the total when no vector ran.
- `compile::lsr` moved an exit test onto a pointer whose limit could wrap. A loop with a length
  near `i64::MIN` ran instead of being skipped. It is older than this change: 79 of 4000
  programs failed on the compiler before it. `lsr::safe_bound` states the ranges that hold.
- A value loaded before a loop did not count as invariant in it, in `indvar::is_invariant` and
  in LICM's own copy of the question. A length read from a struct blocked both passes.

## Outer-loop vectorization

`vectorize::outer` does a loop holding one inner loop a vector of outer
iterations at a time, as gcc does `matmul_rt`'s `j` loop: values that read the
outer counter are carried in lanes (`sum` becomes a `V128` parameter of the
inner header, `b[k*n + j]` a vector load), values that do not are computed once
as scalars and splatted (`a[i*n + k]` is one scalar load). The inner loop may
not store, and each of its loads must be proved apart from every store of the
nest, since the inner iterations for the four `j` run interleaved.

```
cycles      geomean -2.89%  matmul_rt -49.9%  (24 kernels, 5 rounds; the
            other 23 emit the same code)
```

It needed SCCP's single-value parameter removal to run before the vectorizer,
not after: the frontend threads `j` through the inner header unchanged, and
the outer back edge stepped that copy, so the outer loop had no counter. The
move alone is cycle-neutral (five kernels changed code, all within 0.2%).

### A length known at run time, and pointers

The nest took constant ends and arrays it could tell apart, which a function handed a size and
three pointers has neither of. The outer bound is now the flat loop's (`Counter::vector_bound`).
For pointers, the bytes an inner load reads over the whole nest and those a store writes are
compared as ranges on entry (`vectorize/ranges.rs`). An address linear in `k` has its ends at
the first and last `k`, so `b[k*n + j]` needs nothing known about `n`. Millions of cycles, Zen 4:

```
int product, n = 24      before   after   gcc -O2   clang -O2
local arrays, constant     38.1    38.1      30.9        43.7
local arrays, runtime     117.6    47.5      68.1        49.1
pointers, runtime         113.1    51.0      68.0        47.3
```

**A nest too short for a vector pays for the question**: 38% more cycles at `n = 2` and 30% at
`n = 3`, against 40% fewer at `n = 4` and 56% fewer at `n = 8`. Sizes that small are mostly
constants, which ask nothing.

**Three bugs planted in the ranges passed 400 programs, four times over.** Vectors run in order, so a
missed overlap shows only where one round reads what an earlier one of the same vector stored. Aiming the generator
there still caught nothing, because `gen_index.py` printed one element of each array. Reading
them whole caught all of them.

## A 32-bit lane multiply from `pmuludq`

`egraph::vector::mul_dwords` states `a * b` in 32-bit lanes as `pmuludq` on
lanes 0 and 2, again on both operands shifted down a dword, and the low dwords
gathered (`pshufd 0x08` twice, `punpckldq`). It is an equality in the class,
not a lowering, so with a constant factor extraction weighs it against the
shifts-and-adds chain: a factor with many set bits (`hash_mix`'s
`2654435761`) now takes the multiply.

```
cycles      geomean -0.83%  transpose -13.6%  hash_mix -4.9%  funnel_mix -0.6%
            (24 kernels, 5 rounds; the other 21 emit the same code)
```

`transpose`'s `s + b[i] * ((i & 3) + 1)` vectorizes. Its column walk
`b[j*32+i] += a[i*32+j]` steps 128 bytes and stays scalar.

## Records: interleaved loads and stores

`vectorize::groups_of` groups a loop's accesses by base and stride: offsets
inside one stride are fields of one record. Four records are read as four
whole vectors and split into fields by even/odd lane picks (`shufps 0x88/0xDD`
for 32-bit lanes, `punpck{l,h}qdq` for 64-bit), and joined back with
`punpckl/h` when every field is stored; a store to some fields writes each lane
to its record with `pshufd` + `movd`, as gcc does. The stride-2 special case
(sum the even lanes at the exit) is gone: `a[2*i]` is a record of two fields
with one read. A reduction's step is now any chain of its operation holding
`p` once, so `s = s + a - b` and `s = s + x + y` are recognized.

```
cycles      geomean -1.19%  struct_fields -23.1%  array_stride -1.5%
            (24 kernels, 5 rounds; the other 22 emit the same code)
codesize    struct_fields O1 insts 83 -> 153, struct_walk 79 -> 148
```

Over-read: a record whose highest accessed field is not its last reads the
rest in the record after, so the vector loop leaves the last iteration to the
scalar loop. Refused, by design: a store between two loads of one record (the
record is read whole at its first load) and anything between the stores of
one whole record (written whole at its last). `tests/lit/optimization/
vectorize_records.c`.

## Reductions over add, and, or, xor, and masked steps

`vectorize::reductions_of` recognizes `p = p op g` for any of the four
operations, each accumulator starting at the operation's identity, and
`p = (p op g) & mask` where the mask commutes with the operation (any mask for
the bitwise three, the low `k` bits for a sum): the mask is applied once to the
folded total. That second form is the checksum every live kernel ends with,
`total = (total + c[i]) & 1048575`. A sum of sign-extended 16-bit values is
summed by `pmaddwd` against ones, as `psadbw` already did for bytes.

```
cycles      matmul_rt -3.35% (5 rounds); no other live kernel changed code
codesize    matmul_rt O1 insts 128 -> 144, the vector loop and its fold
```

Most loops the old recognizer refused still are, for reasons outside it: a
recurrence that is not a reduction (`lo = (lo + buf[i]) ^ mixed`), a value
that is not lane-wise (a division, a gather), or a body that branches (since done, below).

## Branches in a vectorized body, as masks: 7.6%

`vectorize::flatten` reads a loop body whose arms only compute as one straight line, each
join parameter a `Select`, and the translator says a `Select` as a compare mask and a
blend. The function's own blocks do not change, so the scalar loop that runs the tail keeps
the branches `ifconv` decided to keep. `step_of` reads `c ? p + a : p - b` as
`p + (c ? a : -b)`. Compares are `pcmpgt` and `pcmpeq`, on values exactly a lane wide or
extended from one.

```
cycles, 3 rounds: branchy_filter -64.6%  call_inlinable -55.0%  bitscan -6.8%
                  geomean over 24 -7.56%, the other 21 are the same code
instructions      branchy_filter 102M -> 43M (clang held to one vector: 40M)
```

`pandn` for the case that is zero where the mask is set, and subtracting the choice when
both sides subtract, took `branchy_filter`'s vector loop from 46M to 43M instructions and
about 6% of its cycles. What is left against clang there is that it unrolls by two.

**A heavy arm that is almost never taken loses, and there is no limit against it.** Every
lane computes both arms, so the vector loop pays for work a predicted branch skips. One
`if (v > k) t = t + ...` over 1024 elements, millions of cycles, scalar then vector:

```
operations in the arm     4            8            12           20            28
never taken          21.8 -> 13.4  21.9 -> 16.8  21.8 -> 22.7  21.8 -> 39.0  21.9 -> 55.6
always taken         63.0 -> 13.4  83.4 -> 16.8  83.7 -> 22.7  146  -> 39.0  216  -> 55.8
```

Break-even at never taken is 12 operations, three for each lane. A limit there would be
safe and would give up `x0.26` on every bigger arm that does run: at 28 operations the masks
win once about one element in six takes the arm, before counting a single misprediction.
Nothing here says how often a branch is taken. If profiles or `__builtin_expect` ever do,
this is where to use them.

Control is kept as a tree of the branches taken, whose two sides merge once they are at
one block. The first version matched nested diamonds, and refused every `a && b`, whose two
tests share the arm that does nothing: 120 of 400 generated programs.


## Stores in the arms of a branch: 4 times

A store under a branch refused the loop. There are two answers, by whether every way through
stores. `compile::store_join` moves stores that end every way into a join to the join, and the
branch is left a choice of value. For a store in one arm, `vectorize::flatten` stores in every
lane, putting back what the element held where the branch was not taken. Millions of cycles
on the Zen 4 laptop, 1024 `int`s, 15 runs:

```
                                       before   after   gcc -O2   clang -O2
if (a > 40) b = 40; else b = a;          95.3    21.9      26.6        20.3
if (a > b) b = a - 1;                   103.3    28.3     104.7        71.3
```

No kernel and no older lit program holds either shape: all of them compile to the same code
as before.

**The one-arm form stays out of the scalar loop**, where it would trade a branch the predictor
runs ahead of for a store that every later load of the element waits on.

**A load does not make a store legal.** The memory may be read-only, or another thread's to
write. So a store is added only where the round already stored to the element, or where the
element is in a local whose address does not escape. A loop over pointer parameters with one
arm stays scalar for that reason. SSE2's only masked store, `maskmovdqu`, writes around the
cache and was not timed.

What the round knows of an element has to be dropped at a store that may be to the same one.
Two pointers cannot show a mistake there, since the loop compares them on entry; only one
array indexed two ways can (`b[i]` and `b[i + 2 - 2]`), and `gen_cond.py` missed it until it
spelled indices both ways.

**Escape is asked of each slot, not of the frame.** The `clamp` kernel passes one array to a
function and updates another under an `if`. While any array handed out counted for all of
them, that second loop stayed scalar: 14.7M cycles, 6.4M once judged on its own
(`compile::escape`), where clang has 5.7M. No other program changed.


## `imul` was missing from the operand tables

The allocator lets a two-address result take the register of an operand that dies
(`Op::two_address_src`, `Op::swapped_two_address_src`). `imul r, r` was in neither, so every product
got a register of its own and a copy. `big_multiply -26.3%` (`x1.02` of gcc, from `x1.37`),
`early_exit -3.1%`, 19 more kernels change and stay within 0.6%, and `blend_pixels +21.7%`, which is the
next entry. `imul r, r, imm` stays out: `const_mul` turns `x * 7` into a shift and a subtraction
that reads `x` afterwards.

## The same instructions in another order: 3.73 or 2.08 cycles a round

`blend_pixels`' loop is gcc's plus one `sar`, and takes 3.73 cycles against 2.08. On Zen 4, changing
one thing at a time (`~/.cache/blitz-perf/unit-position/`):

```
no sar                                          2.07
sar, shr, rol right after the two imuls         3.73
add, xor, lea, neg or movzx in its place        3.06
nop or an eliminated mov in its place           2.07
two or three adds in its place                  2.1
sar there, the counter's add moved before it    2.08   same instructions, legal order
an unrelated sar at the top, after the loads
  or between the imuls                          2.08
loop moved by 8, 16 or 32 bytes                 no change
```

So it is neither alignment nor the number of operations. One unit multiplies, two shift, and what fits
is that an operation is given its unit by its position in the group it arrives in, not by which
queue is shortest. AMD does not document the rule.

**Zen 3 does the same.** The same binaries on a Ryzen 5 5600 are within 0.1 cycles of Zen 4 on every
loop but two: with two adds in the shift's place 2.28 against 2.09, and with three 3.25 against 2.09.

**What AMD says.** Up to Zen 4 each unit has its own queue and an operation's queue is picked at
dispatch, which "created a false latency". Zen 5 picks later, to avoid the hazard when "we haven't picked
the right queue statically at dispatch time"
([Mike Clark](https://chipsandcheese.com/2024/07/15/a-video-interview-with-mike-clark-chief-architect-of-zen-at-amd/)).
The [Zen 3 optimization guide](https://kib.kiev.ua/x86docs/AMD/Optimization/) (56665) limits any six operations
in a row to 4 for the ALUs, 2 multiplies and 3 loads and stores (2.9.6), and a cycle to 2 per queue
(2.10.1). How a queue is picked is not published.

**Simulated, close and not exact.** Four queues with one arithmetic unit each, over 22 of the loops. Of 1248
rules without the documented limits, the best is off by 0.54 cycles (root mean square). With them, of
16128, the best is off by 0.37: scarce operations placed first, then units taken in order by
position, and a taken branch ending the group. Rules that pick the emptiest queue do worse. It
gives the slow `sar` loop 3.28 cycles where 3.73 is measured, and takes `sar` twice for a fast loop (2.52
against 3.73). It was chosen from many rules on few loops, so it proves nothing until it predicts others.

**With stores crossed as well, 2.5%.** The loops of the 40 compiled kernels were reordered in the binary, 40
orders each (24 for `global_random`, which has no more), keeping every register, flag and memory dependence and
every length, so nothing else moved. The best was timed again on fresh runs. The geomean is x0.975, and x0.989
without `blend_pixels` (x0.557). Next are `mixed_width` x0.922, `call_in_pressure` x0.946 and `hash_mix` x0.956;
27 of the 40 are within 1.5%. A bad order costs more than a good one gains: `sort_search` x1.143, `hash_mix`
x1.133, `pointer_chase` x1.104. This is what a perfect choice would give after allocation, so ranking orders by a
simulated processor is not worth building. Letting the counter's step pass a store is. Program:
`~/.cache/blitz-perf/loop-orders/permute.py`.

**What an order is worth over the 40 kernels**: the best of 24 (`BLITZ_ORDER`), timed again after it
was chosen, is worth **1.2%** in geomean, under the 3% bar. The median order is the default's speed.
Only `mixed_width` and `call_in_pressure` (16% each) gain more than 3.5%. `blend_pixels` gains nothing, since
no order moves the counter's step across the store.

## A scalar float operation takes its load, an integer one does not

A chain through one memory cell on Zen 4, cycles a round:

```
                          load apart   folded
integer add                     1.01     7.72
addsd, mulsd, addss, mulss     12.01    12.01
```

The fast path from a store to a `mov` is for general registers only, so `mem_fold` folds a load into
scalar float arithmetic and still not into integer arithmetic. `heat_grid -18.0%`,
`float_reduce -1.0%`; no other kernel's code changes. One index over three bases instead of a
pointer a row was worth the same 20% by hand, and nothing on top of the folding.

## Two flaws the new kernels showed

**A branch that steers only branches that go too.** If-conversion refuses to speculate on a value
that steers a branch. In a bit-at-a-time CRC every `if (c & 1)` steers the next, so each was kept for
the sake of another that could have gone. `ifconv::keep_unsteering` starts from every candidate
converted and drops those that steer what is left.

**A compare made twice.** The list scheduler knew nothing of EFLAGS. It put the loop counter's `inc`
between two `cmov`s on one `cmp`, and `flags_remat` repaired that with a second `cmp`. An instruction
that overwrites the flags now waits for their ready readers.

```
                 before    now   gcc -O2      Zen 4, millions of cycles at 100 arguments
crc_bits           55.7   26.0      34.1
best_position      31.3   21.2      21.2
```

One kernel's code changes with the first, three with the second; none is slower.

## Twelve kernels nobody tuned for: slower than gcc

The first 24 kernels put blitz at `x0.80` of `gcc -O2`. Twelve more were written to cover what those
lacked (recursion, linked nodes, 64-bit digits, strings, a hash table, floats, a grid, bytes blended,
a table of minima), all chosen before any was timed and all kept. Cycles on Zen 4, relative:

```
                 gcc    clang                    gcc    clang
crc_bits        x1.65   x6.42    heat_grid      x1.26   x1.93
best_position   x1.48   x2.19    read_numbers   x1.16   x1.10
blend_pixels    x1.47   x1.96    hash_table     x1.10   x1.12
big_multiply    x1.37   x1.49    particles      x1.10   x3.71
tree_walk       x1.29   x0.98    sieve          x1.03   x1.10
edit_distance   x1.28   x1.30    queens         x0.97   x0.98
geomean         x1.25   x1.67
```

So the lead over gcc is on the shapes blitz was tuned on. A new pass that helps only the first 24
moves the average and not the compiler.

## The largest and the smallest element: 2.2 times

A `Select` between the two values its own comparison orders is a reduction
(`Combine::Pick`): a compare makes the mask and a blend takes the winners. SSE2 has no
`pmaxsd`, so it is `pcmpgtd` and three bitwise operations, signed or, with the top bit flipped,
unsigned. `min_max` on Zen 4, millions of cycles at 100 arguments:

```
scalar, before               25.5
blitz                        11.4
one accumulator, by hand     11.3   either blend, xor-and-xor or and-andnot-or
two accumulators, by hand     7.8
clang -O2                     7.5   (two)
gcc -O2                      25.2   (scalar)
```

A largest that is masked each round stays scalar, since a mask changes which value is larger.

## Unsigned counters and `!=` tests

`for (size_t i = 0; i < n; i++)`, `i != n` and `for (i = n; i != 0; i--)` are
vectorized with the test in the loop's own order. Ticks per call for
`d[i] = s[i] * 3`, Zen 3, best of 400:

```
elements                        1      3      8     64     4096
size_t, <        before       3.9    5.5    9.4   55.8   3550.1
                 after        5.5    7.1    6.3   18.9    970.9
                 gcc -O3      4.7    6.3    7.1   18.9    968.1
unsigned int, <  before       6.3    7.9   11.8   65.8   4090.1
                 after        7.9    9.4    8.6   22.8   1095.2
                 gcc -O3      7.9    8.6    8.6   21.2    970.5
int, !=          before       5.5    7.9   11.8   90.5   5867.4
                 after        7.1    8.6    8.6   22.0   1096.2
                 gcc -O3      6.3    8.6    8.6   21.2    970.5
size_t, down     before       4.7    6.7   11.5   72.8   4544.1
                 after        6.5    8.8    7.9   29.1   1630.7
                 gcc -O3      5.5    7.1    8.6   30.7   1632.4
```

A 32-bit counter stays 12% behind gcc: the vector loop extends it to an address every
iteration, where gcc steps a 64-bit one.

The vector test is strict whatever the scalar one is. With `<=` kept, a limit clamped
to the type's least value was still passed by a counter starting there, and
`for (i = INT_MIN; i <= n; i++)` ran four iterations where it should run one.

## Pointers that may overlap

`d[i] = s[i] * 3` through two pointer arguments is vectorized behind a check made
once on entry (`compile::dependence::OverlapCheck`): a subtraction and an unsigned
compare per pair of pointers, whatever the length, since only a distance under one
vector reorders anything. A failed check selects a bound the vector loop's first test
fails, so there is no second copy of the loop.

Ticks per call, Zen 3, best of 400, pointers far apart except in the last row:

```
elements              1      3      4      8     16     64     4096
scale   before      4.0    5.6    6.4    9.6   17.7   68.4   4235.7
        after       5.6    7.1    5.6    7.2    8.8   21.5   1108.8
        gcc -O3     5.5    7.9    7.1    7.9    9.5   19.9    994.7
        clang -O2   8.0   11.2    8.0    8.0    9.6   19.2    876.8
add3    before      5.7    7.2    8.0   12.2   21.2   73.2   5150.6
        after       8.0   10.4    8.0    8.8   11.1   22.3   1491.0
xorb    before      7.3    8.8   10.4   17.0   29.8  107.8   6610.1
        after       7.9   10.3   11.9   18.4    8.7   11.1    238.3
one element apart, before
                    4.8    6.4    7.2   15.5   41.9  180.9   3928.4
        after       6.4    8.7    9.5   18.2   43.5  178.9   3885.7
```

It costs about two ticks where no vector runs and pays from one whole vector on.
`gcc -O2` leaves all three scalar.

The first version ran the overlapping case 33% slower with the same scalar loop but for
one instruction. The scalar loop starts from the vector loop's counter, whose range was
not known, so `mov ecx, r8d` had become `movsxd`. The vector counter only takes values
the scalar one would have, so the vectorizer hands it that range.

## Vectorizer legality as one dependence rule

`compile::dependence` replaced the vectorizer's three
hand-written checks (unit-stride stores, stores that may overlap, a load that
may read another iteration's store). For each pair of accesses with a store
among them it finds the iteration distances at which they share a byte, from
their linear forms, and refuses only a distance inside the vector's window
that the vector order would invert. The vector body now keeps the scalar
effect order; it used to emit every load ahead of every store.

```
identity    952 comparisons: 951 identical, 1 differ (idiom/byte_copy_tail.c -O1)
cycles      no live kernel changed code
```

The one difference is a loop the old check refused and the rule admits:
`src[i] = src[i + 1]` reads each element an iteration before it is
overwritten, so a vector of loads ahead of the vector store reads the same
values. `a[i] = a[i - 1] + 3` stays scalar (distance 1) and `a[i] = a[i - 4]`
vectorizes in `I32x4` (distance 4, a whole window):
`tests/lit/optimization/vectorize_dependence.c`.

## A stored value carried to the next iteration's load

`compile::carry` turns a load of what the previous iteration stored into a
header parameter: the back edges pass the store's value, the preheader passes
one load of the first iteration's location. `nested_carried`'s
`grid[i] = (grid[i] + grid[i-1] + carry) & 1023` reloaded `grid[i - 1]` right
after storing it, which put a store-to-load forward on every iteration's
dependence chain; `gcc` keeps it in a register, which is what its vectorizer
flag buys on that kernel (147M cycles without, 89M with).

It holds when the load's address is the store's one step back as linear forms
in one counter, the store dominates every back edge, no call and no other
store that may alias the load is in the loop, and the preheader's load is
proved inside one stack slot -- it runs even when the loop does not.
`tests/lit/optimization/carry_stored_value.c` covers both directions, a
conditional store and an aliasing one (both kept), and a loop that runs zero
times at one argc.

```
cycles, 24 live kernels against the build before, min of 5 interleaved
  nested_carried -41.0%; everything else within noise
```

**Not done yet**: an array behind a pointer. The seed load is proved safe only
for a stack slot; a pointer argument's array would need its first iteration's
load guarded by the loop's own entry test instead.

## A preheader with one entry passes its values through

LICM's `insert_preheader` gave every new preheader parameters mirroring the
header's and forwarded them, which a block with several entries needs. With
one entry it hid the values: `for (i = 1; ...)` entered the loop with a
parameter of the preheader, not the constant `1`, so every pass after LICM had
to see through a block to learn what the loop starts at -- the loop-carried
store pass could not prove its first load in bounds for exactly that reason.
One entry edge now hands its arguments to the preheader's jump.

Landed with one analysis of address arithmetic in place of four walkers:
`indvar::linear_form` (a class as `sum(k * leaf) + c` over the leaves the
caller accepts). `affine_step`, LSR's grouping of addresses a constant apart,
and the slot-bounds proof are now questions to it. The two had grown apart:
the bounds proof did not follow a `mul`.

```
cycles, 24 live kernels against the build before, min of 5 interleaved
  accum_pair -4.8%; everything else within noise, geomean -0.17%
```

## Early-barrier spills deleted

`compile::barrier::insert_early_barrier_spills` stored every load or call
result whose first consumer was two or more barrier groups later, and reloaded
it at the consumer, with no pressure input at all -- it ran before global
liveness existed. It predates the splitter, which now handles pressure where it
exceeds the budget. In `struct_fields`' update loop it put two loaded fields
through `[rsp]` and `[rsp+8]` and back a few instructions later, at 13 live
values against a budget of 14.

Deleting it was measured before and refused: the corpus improved in aggregate,
but `args` seed 3 stopped compiling. The `-O1` allocator has since gained a
spill loop whose contract is that it always succeeds, and without the pass
every gate passes, that program included.

```
cycles, 24 live kernels, min of 5 interleaved
  struct_fields -38.6%, the only kernel whose code changed; geomean -2.00%
O1 codesize over the changed rows: spills -42.7%, reloads -19.4%, insts -2.5%
O0 codesize: 131 rows changed, every one better (spills -1.75%)
```

## Two-address results coalesced with their operand

`lower` emits `mov dst, operand` before every two-address op whose result
did not get its first operand's register. The colourer was asked for that
register by a hint, which it can take only from a VReg already coloured; its
order is the graph's elimination order, so whether the copy existed came down
to which of the two the order reached first. Making the hint go both ways
helped (1460 innermost-loop instructions against 1469) and was still a
lottery: a change that freed interference edges reshuffled the order and cost
`accum_pair` 4.8%.

`allocate_global` now hands the coalescer every `(operand, result)` pair the
two-address ops name, after the phi copies, so the two become one VReg where
they do not interfere and the copy cannot exist. Three things had assumed it
never would:

- **Two pins in one group.** A phi copy never joined values pinned to
  different registers; `acc + n` joins `n` in RDI to the `acc` it flows back
  into in RSI. `coalesce` takes the pinned VRegs and refuses such a merge
  (`sum_to` returned garbage without it).
- **One definition per VReg in lowering.** The projections lowered with their
  division were recorded by result VReg and every instruction with that
  result skipped, so `i % 13 + 1` merged with the remainder lost its `+ 1`.
  They are recorded by position now.
- **"Is the result read" by VReg.** A flags-only `sub` merged with its operand
  looked read and lost its `cmp` form. A result nothing reads is not offered
  for a merge; it needs no register.

The interference rule also lets a `lea`, `movsx` or `movzx` result take any
operand that dies at it (`Op::reads_operands_before_writing`), which is what
makes a pointer stepped as `p + 128` around a loop share `p`'s register.

```
O1 codesize over changed rows: copies -20.5%, insts -4.2%, bytes -3.6%,
  spills -18.5%, reloads -11.9%
innermost-loop instructions over the 24 live kernels: 1469 -> 1408
cycles, 24 live kernels, min of 5 interleaved
  geomean -1.28%   faster 16, slower 8, worst pointer_chase +1.8% (its noise)
  hash_mix -8.6%  sort_search -5.6%  early_exit -5.6%  state_machine -4.4%
```

## A scalar SSE result merged into its register's old contents

`cvtsi2sd`, `cvtsi2ss`, `sqrtsd`, `sqrtss`, `cvtsd2ss` and `cvtss2sd` write
the low lane and keep the rest of the destination, so each waits for whatever
last wrote it. Lowering now puts `pxor dst, dst` in front unless the
destination is also the source (`lower::with_merge_broken`), as gcc does, and
`MachInst::uses` lists the destination for all six -- recorded as a full
write, the dead-instruction pass would have deleted the `pxor` as a value
nobody reads.

It was latent: whether it bit depended on the register the allocator chose.
`float_convert`'s loop converts, multiplies and adds into a temporary and
accumulates it; with the temporary in `xmm0` it ran at 3.7 cycles an
iteration, and the allocator change that put it in `xmm1` made it 10.2 --
`2.7x` the kernel's cycles, identical instructions and placement. With the
breaker both choices run at 3.7.

```
cycles, 24 live kernels against HEAD, min of 3 interleaved
  geomean +0.24%; the two largest moves, sort_search +3.9% and
  pointer_chase +2.6%, are on byte-identical code
O1 codesize over changed rows: insts +1.03%
```

That last line is why `compare_perf.sh` now marks a kernel whose emitted code
did not change as `same code`: `sort_search` and `pointer_chase` measured 3%
to 4% apart with identical `.text`, three times the noise the script claimed.

## Loop pads decided one loop at a time

`emit::align` decided every loop's pad from one layout, applied them all, and
repeated for eight rounds. A pad moves everything after its header, so each
decision was made against positions the others then moved, and nested loops
chased each other without settling: on `branchy_filter` the eight rounds
never repeated a set of pads, and the last round's mix left the inner loop's
header at `0x144`, off its 16-byte boundary, with all eight of its branches in
one 64-byte line -- the op-cache limit `OC_BRANCHES_PER_LINE` exists to avoid.
Code one instruction shorter elsewhere in the function produced that mix and
ran `+65.6%` cycles with identical loop code and branch misses. HEAD's good
placement was the same lottery won.

Each loop is now decided in program order against the layout every decision
so far produces, shifting the offsets after its header in place
(`Layout::repad`) rather than re-encoding: re-encoding per loop took the
6048-line input from 0.17 s to 0.46 s, and the shift brings it back to 0.16 s.
`nested_loop_pads_are_settled` checks every loop re-decides to its own pad,
and fails under the simultaneous scheme.

```
cycles, 24 live kernels against HEAD, min of 5 interleaved
  geomean +0.03%   faster 11, slower 13
  byte_copy -3.6%  sort_search -2.2%  ...  transpose +6.3%
```

`transpose`'s inner loop moved from across two lines into one (`0x190` to
`0x180`), which the rule prefers, and ran 6% slower at `ARGS=100`; at four
arguments the same binary is faster, and samples at 100 vary by 6% run to run.
What the placement costs there is not something the line model sees. The
change is worth having for the 66% it stops depending on luck.

## Vectorized init loops, and loop placement in real lines

`compile::vectorize` does a counted loop sixteen bytes at a time when every
store is `a[i] = f(...)` at a unit stride and `f` is lane-wise in the store's
width. It took every init loop of the seven kernels `gcc` vectorizes, in byte,
word and dword lanes; reductions, the reverse copy and strided fields are
refused and stay queued.

```
cycles, 24 live kernels against the build before it, min of 5 interleaved
  geomean -8.31%   faster 17, slower 7, worst +1.22% (float_reduce, code unchanged)
  state_machine -45.1%  byte_copy -41.8%  array_stride -28.6%  transpose -16.6%
  mixed_width -14.7%  branchy_filter -7.9%  accum_pair -5.7%  histogram -4.8%
```

**The vectorizer alone measured `-6.39%` with three kernels slower, and none
of the three was the vector loop's fault.** `array_stride` ran 22% fewer
instructions and 10% more cycles. Store-to-load forwarding was the first
suspect -- sixteen-byte stores read back as four-byte loads -- and the counters
cleared it: `ls_bad_status2.stli_other` 3150 against 3894 over 150M cycles.
Op-cache mode switches were flat too. The cause was the reading loop's
position: byte-identical code that sat in one 64-byte line at `0x401110` sat
across two at `0x401170`, so each iteration fetched two op-cache lines for a
loop whose only carried dependence is a one-cycle add.

Two fixes in `emit::align`, each found by the previous one going wrong:

- **A body that fits a line is placed in one** (`choose_pad`'s third key, after
  branch excess). Applied to every loop it moved an enclosing loop for one line
  fewer and pushed `call_hot`'s call loop across a line, `+14%`; restricted to
  bodies of at most 64 bytes, that went away.
- **Functions and `.text` are aligned to 64, not 16.** The pass reasons in
  offsets from the function's first byte, which name a line only if that byte
  starts one. `call_hot`'s `main` began at 32 mod 64, so every line the pass
  computed -- for this rule and for the op-cache branch limit before it -- was
  half a line off, and a loop it placed "in one line" landed across two.

The static cost is the transform's shape: over the changed codesize rows
instructions rise about 30%, a vector loop spliced in front of each scalar
loop that stays as its tail.

**Sums followed**: a header parameter the loop only adds to (`p = p + g`) is
carried as a `V128` accumulator from zero and folded at a `vec_exit` block by
shuffles and adds onto the scalar start. A zero-extended byte is summed by
`psadbw` against zero into 64-bit lanes, never widened. `byte_copy` `-55.0%`
on top of the above (its two byte sums share one loop), everything else within
1.2%, geomean `-3.32%`. Products by a non-constant (`transpose`) and strided
loops (`array_stride`) are refused and stay queued.

**Loops counting down followed**: a counter stepping by -1 under `i >= limit`
is done from the top, each vector covering `v-L+1..=v`. It needed
`indvar::increment_of` to read `i - 1` as a step at all -- it knew only
`i + k`, so no pass saw a descending loop's counter. `byte_copy` `-28.3%` (its
backward copy), everything else within 1%, geomean `-1.31%`.

**Stride-2 sums followed**: a sum of loads over every other element reads the
vectors whole, sums every lane, and folds only the even lanes at the exit --
one shuffle-add fewer than a full fold, no gather. The last iteration is left
to the scalar loop, since a vector over it reads one element past the last the
scalar loop reads (`tests/lit/optimization/vectorize_stride2.c` puts that
element past the array). `array_stride` `-9.5%`, the rest within 1%.

## A two-address cost model

**Reverted, and the reason generalizes past this change.** x86-64 arithmetic is
two-address, so `lower` emits `mov dst, src` whenever the result did not get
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

**What is left, if anything.** An address read by another node is charged the `lea` it
takes, in `extract`. An address that is a block argument is a `lea` too, and nothing says so. Alone it
measured `-0.04%` instructions, so it is a correctness-of-model fix with no
payoff, and the case that wants it -- `p + 4` on a strength-reduced pointer --
is better fixed by making the update and the parameter share a register than by
pricing.

## A loop's next index, computed after the last read of the old one

`i + 1` computed above a load that still reads `i` is live together with `i`. The two then
take two registers, and the back edge copies one to the other. The copy also keeps a loop
that is its own header from closing on its conditional branch. `compile::list_schedule`
puts every reader of `i` first (`read_before_overwritten`). Over the `-O1` codesize rows that changed, together with one `lea` for
`base + i*8 + 16` and no second `movzx` after a byte load:

```
copies  2473 -> 2267  -8.3%    better 75  worse 0
insts  13775 -> 13523 -1.8%    better 79  worse 0
```

`examples/checksum.rs` written with its increment in the loop body: 24.6us to 14.8us.
The kernels do not move: tinyc gives every `for` an increment block of its own, which had
hidden this. 18 of 24 are faster, none by 2%, and the geomean is +0.25% because of one row.

**That row, `mixed_width` at +8.8%, is placement.** Its inner loop is the same instructions
at another address. With the inner loop run 8 times as often, clean runs still differ by
7%. With it removed, the code that did change takes the same cycles on 5.5% fewer instructions.
The same loop assembled by hand at 16 offsets in a 64-byte line spans 8.4%, and the start
of the line is among the slower ones.

**The barrier groups were derived twice**, once to sort the block and once to place its
stores. As soon as the two disagreed, a store went behind a load it had to precede. The
groups the block was sorted by are now the ones its stores are placed by, before anything
else is inserted.

**A call that returns nothing was placed after the flags were repaired**, so nothing saw that
it overwrites them: `f(c == 0 ? 5 : 10); if (c == 0)` compared once, and branched on what the
call left behind. `verify_flags_liveness` read the same incomplete schedule and passed it. No
generator made a condition with a use on each side of such a call. `gen_state.py` does now.

## If-conversion's speculation budget

**Landed.** An arm may make one cheap, non-trapping integer operation
unconditional (`ifconv::SPECULATION_BUDGET`), and what both arms pass, or what
the branching block computes anyway, costs nothing. Alone it was `hash_mix
-61%` -- 6.9M branch misses to 0.13M, its `if (h & 1) odd++` a coin flip --
and `byte_copy +40%`, `histogram +4.5%`. **Both losses were one shape**: the
selected value steers, feeding a loop's exit test (`i = 256` against `i + 1`)
or a load address (a bucket index), so a branch the predictor ran ahead of
became a data dependence every later iteration waits on.

So a speculating conversion is refused when its selected value steers --
anything a branch condition or a memory address is computed from, followed
back through block parameters' incoming edges (`ifconv::steering_classes`).
**The guard is for speculation only, and that was measured too**: applied to
every conversion it refused `state_machine`'s three next-state selects between
constants, which `HEAD` already made, and cost it `+4.17%` over 7 rounds.

```
live: 1 of 24 kernels changes, hash_mix -56.37% (5 rounds); 23 identical
all corpora, changed rows: insts -0.19%  bytes -0.26%  copies +0.96%
```

The copies rise because a `cmov` is two-address; see the next entry for why
that is not a cost.

## Which values leave the registers at a call

Lua's interpreter loop kept its program counter, base and current instruction on the stack while five of the six
callee-saved registers stood empty. Three flaws of the splitter, each measured on a Lua script (gcc 42.7M cycles):

| change | M cycles | M instructions |
|---|---|---|
| before | 69.4 | 318.8 |
| a value already moved for one call is not counted at the next | 65.1 | 304.0 |
| the values read least leave, reads weighted by loop depth | 57.6 | 271.7 |
| what leaves for calls leaves before block parameters are judged | 54.9 | 259.4 |

The first is a miscount: each of 85 cases with a call saw all 19 values live across the loop, though the calls before it had
already moved most of them, and made up for the difference with values of its own. The second replaces the length of a
value's range in the block of the call, which says nothing of a value that leaves at every use in the function. Inside one
block length still wins (see Belady's rule). The third halved the frame: parameters went to slots for pressure that was
about to go away.

Over the changed codesize rows reloads fall 23%, instructions 0.8%, and spills rise 4%. The kernels that change
are level: seven of them from -0.7% to +1.3%, geomean +0.08%.

**Cost for each call crossed lost.** A value live across ten calls relieves all ten, so dividing its cost by the calls it
crosses looked right: `args` seed 19 stores 91 values where it stored 28. Lua took 16% more cycles (63.8M), since the values its
loop reads cross the most calls. Counting the store with the reads, or crossings as a tiebreak, changed nothing.

**Block frequencies instead of loop depth lost.** Depth gives a rare branch in a loop the weight of the loop. Guessing
each block's frequency from the CFG (Wu and Larus: equal branches, a loop stayed in 7 times out of 8) mends that, and made
Lua 10% slower (60.1M) and the stack accesses of 748 test programs 0.5% more. It moved three of the five values picked at the
first call, and which of those a script reads depends on the script. A profile would settle it. A guess does not.

## `goto *` in Lua, and ten instructions too many for every opcode

Lua 5.5 with its loop as `goto *` and as `switch` (`~/.cache/blitz-perf/lua-goto/`):

| build | M cycles | M instructions |
|---|---|---|
| blitz, `switch` | 55.7 | 267.6 |
| blitz, `goto *` | 57.4 | 273.4 |
| + a copy of the dispatch for each of 78 `goto *`, patched in | 57.4 | 273.4 |
| + a jump on the index of the table | 54.7 | 258.9 |
| gcc -O2, `switch` and `goto *` | 43.1, 42.4 | 200.3, 184.3 |
| clang -O2, `switch` and `goto *` | 45.7, 41.4 | 208.3, 190.0 |

**One jump for all is as good as one each.** The classic reason to copy the dispatch is a branch predictor that keeps one
target for each jump. Zen 4 predicts by the path that led there: 19 thousand of 4.26 million indirect jumps were wrong, with one
jump and with 78. gcc keeps 9 of them and clang 27.

**A label's address is a number here**, so `goto *table[x]` read the number and then the jump table. Where every `goto *` goes
through one `static` table that the function names nowhere else, tinyc jumps on `x`.

**Where the rest is.** Both builds, single-stepped over the same 165,736 opcodes, by opcode: blitz needs about ten
instructions more in nearly each (`OP_ADDI` 39 against 29). `step.c`, `cmp.py` and `path.py` there do it. Besides the
second table: `trap`, which each opcode loads twice and stores back to the slot it came from (3); a zero extension of what is
extended already (1 or 2); an address computed for one store (1); a jump to a jump (1).

**A zero extension cannot be merged with its operand.** Offered to `coalesce`, it broke Lua: lowering takes an instruction's
width from the type of its result, and merged values have one name and one type. As a preference in the colouring
(`copies::two_address_hints`) it takes an instruction out of 27 test programs. Not for a parameter, whose upper bits are
undefined: `movzx rax, dil` became `movzx rdi, dil; mov rax, rdi`.

## A spilled block parameter gets the slot itself: 1% to 2% on six outside programs

Lua's `trap` has no register. Each opcode loaded it to test it, loaded it again for the jump to the dispatch, and the dispatch
stored it back to the slot it came from. Two causes, both in the splitter:

- A value that leaves the register file across a call was stored behind its definition. For a block parameter that is its marker,
  so every way into the block needed it in a register first. `split_across_blocks` now gives such a parameter the slot, as the
  rules for pressure did already.
- Each opcode ends in a join with a `trap` of its own, which is only passed on. `params::route_feeders` puts a parameter like that
  in the slot of the one it feeds. In a slot of its own, joined later by `slot_sharing`, the copy still took a register while
  colouring, and the opcode moved out of `rax` for it.

| program | cycles | instructions |
|---|---|---|
| bzip2 | -2.2% | -2.9% |
| wren | -2.2% | -2.7% |
| miniz | -1.9% | -3.4% |
| lz4 | -1.5% | -2.9% |
| Lua, `goto *` | -1.4% | -1.0% |
| sqlite | -1.2% | -4.1% |
| quickjs | -0.7% | -3.1% |

The others are within 0.7%. The price is code size: one store at the top of a block becomes one on each way into it, and as many
run as before. `memory_calls.c` grows by 6%.

**What is left in Lua**: an opcode with a slow path has a join in front of the test as well, whose `trap` is read by the test and so
is no feeder. It is stored once for nothing. The rule for it weighs a set of parameters at once: loads and stores on the edges
between them, against a reload for each read.

## Where a function starts in its line: 30%, by what the branch predictor can tell apart

`call_in_pressure` lost 14% to the change above with 9% fewer instructions. All of it was mispredictions, 0.3 million to 1.3, of
one branch that depends on data and had not changed. The loop's closing jump had. Sliding that jump alone:

| the 5-byte `jmp` starts at | Mcycles | million mispredictions |
|---|---|---|
| 0x1f7 to 0x1fb | 116 to 120 | 0.1 to 0.3 |
| 0x1fc to 0x1ff | 150 to 152 | 1.3 |

From 0x1fc on its last byte is in the next 64-byte line. An extra taken jump in the loop cures it too, and an extra branch never
taken does not. That fits a predictor that remembers the path as the addresses of the taken jumps, mixed into few bits: two paths
that mix to the same bits share one prediction. How Zen 4 mixes them is not published.

Starting the function at each third byte of a line, both versions run from 113 to 152 Mcycles. The new one is ahead by 1.8% at the
median. Addresses 64 bytes apart all agree with each other, so moving a function by whole lines shows nothing.

Ruled out on the way: the number of stores between a store and its reload. Up to 14 cost nothing.

## `popcnt`, `lzcnt`, BMI1 and BMI2

The same compiler with `BLITZ_CPU=x86-64-v3` and without, in cycles:

| program | change |
|---|---|
| a loop that sums `__builtin_popcountl` | 86.1M to 26.9M, gcc -O2 99.2M to 17.8M |
| `queens` | -5.6% |
| `read_numbers` | -1.2% |
| `bitscan` | -0.9% |

The other 37 kernels have no use for them. gcc's loop above reads memory in the `popcnt` and steps one pointer. Then the two
extra instructions of ours, a count cut to `int` and widened again, went too ("widened_back").

**`shlx` is priced below its five bytes** (2.5): the form by CL also costs a `mov` into it and often a copy of the value.

**What a shift reads of its count** is 5 or 6 bits, so a mask or an extension in front of it is work for nothing. Without
them, 6 test programs got smaller at `-O1` and none larger, on the baseline too.

## SSE4.1, AVX2 and vectors of 32 bytes

What they are worth to clang -O2, over the 30 kernels where its AVX2 build has 32-byte vectors, in cycles (others used about
20% of the processor meanwhile):

| step | geomean |
|---|---|
| `x86-64-v2` over SSE2 | -17.2% |
| `x86-64-v3` with 16-byte vectors over `x86-64-v2` | -2.9% |
| 32-byte vectors over 16-byte ones, both `x86-64-v3` | -9.7% |

The width pays in `branchy_filter` -45%, `bitscan` -45%, `particles` -42%, `array_stride` -34%, `byte_copy` -29%, `min_max` -24%,
`clamp` -20% and `heat_grid` -14%. It costs in `tail_recursion` +8%, `matmul_rt`, `state_machine` and `struct_fields` +4%.

**`pminsd` and its kin, and `pmulld`, in blitz**, as `x86-64-v2` with and without them: `min_max` -52.6%, `matmul_rt` -44.1%,
`matmul_arg` -39.2%, `clamp` -33.9%, `branchy_filter` -19.9%. A minimum was a comparison, two `pxor` and a `pand`. The rule
(`extreme` in `egraph/vector.rs`) reads it back from that choice, so the vectorizer does not ask what the processor has.

**Vectors of 32 bytes in blitz** (`vectorize/ymm.rs`), as `x86-64-v3` with and without them, over the 30 kernels whose code
changes: geomean -10.2%. `branchy_filter` -47.5%, `call_inlinable` -46.2%, `particles` -41.6%, `blend_pixels` -33.5%,
`clamp` -23.2%, `min_max` -21.6%, `bitscan` -12.9%, `heat_grid` -12.1%, `array_stride` -8.4%, `sieve` -7.6%. The rest are
within 5%.

Nests done a vector of outer iterations at a time (`nest_in_front`), against the same with 16 bytes: `matmul_rt` -43.9%,
`matmul_arg` -31.3%. The value every column multiplies by is spread with one `vpbroadcastd`. `early_exit` costs 1.5% to 1.7%
with 32-byte vectors, in two runs.

AVX2 does to each half of a register what SSE2 does to a whole one, shuffles included. So the 16-byte loop is widened as it
is, one half per round, and the vectorizer did not have to learn a second width.

## A plan that does not colour, made again for fewer registers

When the splitter had nothing left to do and the function still did not colour, it held back one register across calls, once, and
then left the rest to the allocator's own spilling, which places a value worse and cannot take a block parameter. It now
plans for up to three registers less (`MOST_HELD_BACK`). In the 12 programs of the size baselines this reaches: 112 spills to
72, 304 reloads to 277, bytes -1.7%. No kernel changes and `big.c` costs the same to compile. One `args` program under 1499
`BLITZ_STRESS` seeds of `regs,passes`: 9 did not compile, now none.

## A register parameter held until the last parameter was loaded

The interference graph gave each parameter that arrives in a register an edge to everything named up to the block's last
parameter marker. The markers of stack parameters are loads and stand behind it, so six register parameters interfered with
all of them, stored already or not. With 10 loads whose values live on, that is a clique of 16 for 15 registers, at a real peak
of 9: the splitter stored the first parameter again and again, over 50 times, and `-O1` gave up. A parameter now interferes with what is named
up to its own marker, and from there on its liveness says the rest. `fifteen_int_params.c`: 193 instructions to 134,
61 spills to 11, 10 reloads to 2. Of 40 kernels none changed. Found by passing 128-bit integers in `gen_abi.py`, which puts
more words on the stack than 25 parameters of any other kind.

## Slot routing ranked by cost, not by count

`split::params::route_to_slots` routed a block parameter through a slot
at an over-budget point unless the values the pressure loop could spill there
outnumbered twice the excess. Count, not cost: in `call_in_pressure`'s inner
loop 22 values were live against 14 registers, and the 5 spillable ones were the
constant 0, `argc` and three temporaries, so the rule routed 10 parameters, 7 of
them accumulators the loop reads every iteration, while `rbp`, `r11`, `r14` and
`r15` sat unused. The rule now ranks every value that could leave the register
file at that point, parameters by their loop-weighted reads and everything else
by what the pressure loop would pay (nothing for a rematerializable value), takes
the cheapest excess, and routes only the parameters among them. 7 routed, 4 of
them accumulators; gcc keeps 3 in memory with one register more.

Code: innermost-loop `[rsp+disp]` instructions over the 24 `live` kernels 46 to
28 (`call_in_pressure` 39 to 21); over the 26 changed codesize rows spills
`-19.3%`, reloads `-8.8%`, instructions `-1.09%`, bytes `-1.33%`, copies
`-0.18%`. **Cycles: `-0.05%` geomean, every kernel inside 1%**, `call_in_pressure`
`-0.76%` with 30% fewer reloads. Its slots hit L1 and forward from the store, so
the loop is bound by the accumulators' dependence chains, not by the traffic. A
spill in a loop is cheap on Zen 3 when it lands off the critical path; rank the
remaining spill work by what the slot load delays, not by how many there are.

## Register copies in loops: sorted, and not a cycle cost

**191 of the 1049 instructions in the innermost loops of the 24 `live`
kernels are register-to-register copies**, and `python3 tests/loop_census.py
--copies` sorts them by the shape that says who emitted them: **98 two-address**
fixups (41 of them in `call_in_pressure`), **53 index** zero extensions, **8 edge**
copies, **32 other**. The `other` list held one real waste: `byte_copy`'s compare
loop paid `mov edi,esi; mov esi,edi; mov edi,eax` per iteration -- a dead write
and a no-op -- because coalescing took copies in block order and the arm that
runs once (`first_diff = i; i = 256`) claimed the join parameter's register
before the arm that runs every iteration. `cfg::coalescing_candidates` now offers
them heaviest first, `10^depth` per copy summed per pair of values, and that loop
has no copies left.

**It is worth nothing in cycles, and that is the finding.** Copies `-1.51%` and
instructions `-0.35%` over the 56 changed rows; cycles over the 24 `live`
kernels `+0.12%` geomean, 11 faster and 13 slower, every kernel inside the
`2.8%` an unchanged one (`sort_search`) moved by. `byte_copy`, three copies
lighter per iteration of one of its loops, moved `+0.37%`. A `mov` between
registers is eliminated at rename on Zen 3, as the two-address entry above
already says from the other side, so a census of copies ranks front-end slots,
not cycles. The ordering stays because it is the right order and costs nothing;
**do not open a copy-removal project on a static count**. The two-address and
index shares are the same story -- both are eliminated moves.

## Loop strength reduction

`compile::lsr` turns an address recomputed from the induction variable into a
pointer the loop carries, and is **on at -O1**:

```
cycles, 24 live kernels against the build before, min of 5 interleaved
  geomean -4.06%   faster 13, slower 11; every kernel whose code changed is
  faster or within 0.6%
  transpose -43.3%  matmul_rt -30.8%  struct_fields -3.3%  nested_carried -1.6%
innermost-loop movsxd over the 24 kernels: 21 -> 9
O1 codesize over the 23 changed rows: insts +3.9%, spills 17 -> 32,
  reloads 38 -> 49 -- outside the hot loops but for struct_fields (4 -> 6)
```

It was written and left off for losing on every row it changed (`+8.1%`
instructions over five programs). Two causes, neither in the pass:

- **It reduced nothing in a nest.** `indvar::rebuild_at_entry` refused every
  block parameter, including one from outside the loop, so `a[i*32 + j]` --
  `i` the outer loop's header parameter -- was "not computable on entry", the
  subscript shape the pass exists for. A value defined outside the loop is
  available in the preheader and is now kept as it is.
- **The pointer's update cost a copy.** `p + 128` extracts as `lea`, and the
  interference graph gave a result an edge to every value live before it,
  operands included, so the stepped pointer could never take `p`'s register:
  `lea rcx, [r9+0x80]; mov r9, rcx` on every back edge. A `lea` reads its
  operands before writing, and now may reuse one that dies there
  (`Op::reads_operands_before_writing`); see "Two-address results coalesced
  with their operand".

`transpose`'s transpose loop went from 13 instructions to 9 with both.

**Then the exit test, and one pointer per record.** A loop whose index feeds
only addresses kept it for its test alone (`inc ecx; cmp ecx, 0x20`). When
nothing else reads the index, `lsr::replace_exit_test` compares a pointer
against its address at the bound -- computed once in the preheader -- with the
unsigned order that matches the index's signed one, and removes the index.
Done alone it cost `struct_fields` 1.7%: its four field addresses had four
pointers, and the limit, rebuilt in the header under that pressure, stopped
rotation (`compile::rotate` copied no `lea`, though a `lea` reads no memory
and has no RIP-relative form). Addresses a constant apart now share a pointer
(`recs[i].a` to `.total` are `[p]` to `[p+12]`), and rotation copies a `lea`.

```
cycles against LSR without it, min of 5 interleaved
  matmul_rt -7.2%; every other kernel whose code changed within its noise
  (struct_fields +0.2%, transpose +1.3%); 21 kernels same code
O1 codesize over the 11 changed rows: insts -5.1%, spills 9 -> 2,
  reloads 12 -> 2
```

**Two findings from the pass's first version.** A
loop-invariant value threaded through an inner header as a block parameter --
`n` and `i` in `a[i*n + k]` -- is not invariant to
`licm::is_class_loop_invariant`, whose rule is that every parameter of a
loop-body block is loop-defined. That rule is right for the recurrence and wrong
for everything riding beside it, and taking the delegated answer left the pass
with nothing to reduce anywhere. **A constant riding beside it is now gone
before any of them looks**: `compile::sccp` meets optimistically over the cycle
of parameters a loop nest threads a value through, so `n = 24` folds and
`i * n` becomes two `lea`s. On the generated corpus that is -18% instructions,
-58% spills and -53% reloads over the 58 changed rows; the `live` kernels hold
few such constants and only `matmul_rt` changed, within noise. **So is any
other value carried unchanged**: the same pass removes every parameter whose
incoming values are one value (Braun et al.'s trivial-phi removal), so `i` in
the `k` loop is the outer loop's value, not a parameter of the inner header.
Measured with the two changes it needed (the splitter discounting values it
has already planned to evict, and a branch's one-sided edge copies moved out
of line), against the build before it, cycles over the 24 `live` kernels:
**geomean -5.24%**, 16 faster and 8 slower. `mixed_width` -41%, `accum_pair`
-18%, `sort_search` -16%, `call_in_pressure` -15%, `call_hot` -12%,
`histogram` -9%; `byte_copy` +8% and `transpose` +3.8%. Slot routing then
stopped choosing hot loops' own parameters (weighting reads by loop depth and
not re-routing at each point of one over-budget stretch): against the commit
before, `accum_pair` -16.5%, `sort_search` -10.7%, `byte_copy` -10.3%,
`call_in_pressure` -3.9%, nothing else changed. Innermost-loop `[rsp+disp]`
traffic over the 24 kernels went 224 -> 46 across the two.
Codesize over the changed rows: -9.3% instructions, -45% spills, -43% reloads.
Running it after LICM instead cost `early_exit` +45%: an invariant read from a
value that had been a header parameter was recomputed in the body. And **a scaled index is part of every load and
store's encoding**, so the textbook win is much narrower here than on a
load/store architecture: `a[i]` costs one `movsxd` and reducing it trades a free
expression for a live register. What is left is the subscript the addressing
mode cannot hold.

## A counter is worth removing when only encodable addresses keep it

`edit_distance` was 27% behind gcc with no single cause. Its loop was edited by hand into gcc's, one difference at a
time (`~/.cache/blitz-perf/edit/variants.py`, percent of the loop as it was):

| changed | alone | with the first five |
|---|---|---|
| loop limit in a register | +1.0% | |
| test at the bottom | +0.9% | |
| `row[j]` through a pointer | -0.2% | |
| byte load folded into its compare | +0.7% | |
| `a[i - 1]` read once per row | +1.2% | -8.4% all five |
| zero made by `xor` ahead of the compare | -1.9% | -12.9% |
| no counter beside the pointers | | -15.3% |
| all, with two register copies gone | | -20.9%, gcc's own time |

**No flaw shows up alone.** The loop is bound by how many instructions it has, so a test of one change at a time says
that nothing matters.

Most of them had one cause. `lsr` skipped `row[j]` because `[base + j*4]` is free to encode, which is right for
the address and wrong for the loop: it was the last reader of the counter. The counter then cost its step, a sign
extension and a register, the register pushed the loop limit into a slot, and the reload kept `rotate` from closing the
loop on its test. `lsr::retire_counter` now decides for the whole loop and takes every address when the new pointers are
fewer than the instructions the counter costs.

```text
edit_distance -13.4%   the other 39 within noise, 2 of 40 change code   O1 rows changed: 8, insts +1.15% (set-up)
```

Left in that loop: `!=` as 0 or 1 through `cmovne` with both constants loaded (`setne` over an `xor` zero is worth about
3%), the byte load beside its compare, and `a[i - 1]` read every round.

## Where the trace goes when it runs out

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

## Reload reuse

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

**Values the splitter evicts for pressure** did not share until `hash_table`'s cleared arrays showed it: the zero vector was
stored over a call and loaded before each of 12 stores in a row. They now go through the same `reload_runs` as routed
parameters, and a constant vector is loaded again from `.rodata` (`pxor` for zero) where it had been stored to a slot.
Changed programs: `reloads -18%`, `spills -64%`, `insts -0.5%`, `bytes -1.4%`. Sharing a scalar constant or an address as well
gave the same loads and twice the added copies, so each reader still makes its own. The kernels are
within noise except `sieve`.

`sieve`, 10 to 11% slower, is placement: its instructions are the same and `pxor` is shorter than the load it replaced. By hand, with
the scan loop 16 bytes into its line, the marking loop at 0, 16, 32 and 48 bytes takes 11.02, 11.12, 11.14 and 12.05M
cycles, and it moved to 48. With the scan loop at 48, where it crosses into the next line, all four take 13.5 to 13.9M. The
14-byte marking loop fits its line at 48, so why that costs 9% is not known.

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

## Belady's rule for the spill victim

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

## Correcting LICM's pressure estimate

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

## Exempting the rematerializable classes from the placement threshold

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

## Finish the `-O0` allocator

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

## The last capacity failure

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

## The allocator's liveness disagrees with the emitted code's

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

## Copies were a third of what blitz emitted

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

## Folding a stack slot into the addressing mode that reads it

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

## Weighting class placement by loop depth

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

## A constant multiply had no immediate form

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

## Everything was live at a `ret`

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

## The layout trace ranked a loop's exit above its body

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

## Loop rotation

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

## Loop bodies were laid out where dominance put them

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

## A cost model that can see a constant being materialized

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

## SCCP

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

## Dominance-scoped elaboration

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

## Tail call optimization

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

## A self tail call as a loop in the IR

`compile::tail_loop` turns a self tail call into a jump before inlining. The jump
`tail_call` makes comes after allocation, so no loop pass saw that loop, and the inliner
refused the function as recursive.

```
                                          cycles
tail_recursion, before                    12.6M
tail_recursion, self tail call a loop     10.0M     -21% (-22.4% in compare_perf)
  and even_step/odd_step merged by hand    9.7M      -3.0% more
  and step's sum as a formula by hand      6.7M      -33% more
  both by hand                             6.2M
gcc -O2                                   11.3M
clang -O2                                  4.1M

Ackermann, before                         12.0M     38.8M instructions
Ackermann, now                            10.5M     47.8M instructions
Ackermann, now, without LICM               8.4M     31.6M instructions
gcc -O2                                   12.0M
```

`step` is inlined into `main` and its mask leaves the loop. Merging two functions that
tail-call each other was worth 3.0% then. Once `step` was a formula it was worth 36%, and
`compile::tail_cycle` does it: see the next entry.

Of the 1008 identity comparisons four changed, all recursive functions. A generator of
the shape (`gen_tail.py`) had to pass one invocation's array to the next, read after the
next filled its own: an array that is refilled and never handed on gives the right answer
even when two invocations share a frame.

## Functions that tail-call each other, as one loop: 36% on `tail_recursion`

`even_step` ends by calling `odd_step`, which ends by calling `even_step`. `compile::tail_cycle` inlines
the rest of the cycle into one of its functions, whose calls to itself are then a loop.

```
                                          cycles    instructions
tail_recursion, before                    16.54M    67.1M
the cycle one loop (by hand and now)      10.54M    37.2M
  and the loop's `test` left out by hand   9.05M    37.2M
clang -O2                                  9.32M    33.0M
```

Half the gain is the mask `& 65535` leaving the loop, which no pass could do across a call.
What is left is one instruction. The loop ends in `lea r8d, [rcx-1]; ...; test r8d, r8d; jg`, where
`sub r8d, 2; jg` has the flags already. The two differ where the subtraction wraps, so the compare
needs a proof that it does not.

Two patches of that `test` first said it was worth nothing. A `nop` in the bytes it freed stood between
the `sub` and the `jg`, and the processor joins the two into one operation only when they touch: 11.4M
with the `nop` there, 9.05M with it anywhere else. Pad a patched binary in front of the pair.

## A summing loop as a formula

`compile::closed_form` replaces a loop that only counts and sums. On `tail_recursion`,
the one `live` kernel with such a loop:

```
                              cycles
loop                          9.97M
closed_form                   6.84M    -31%
formula written in the C      6.72M
gcc -O2                      11.26M
clang -O2                     4.05M
```

Merging `even_step` and `odd_step` by hand as well reaches 6.24M. The rest of the gap to
clang is not explained.

Three bugs were planted. The generator caught a halving that loses a bit (58 of 400) at
once. It missed an extension taken as linear over a counter that wraps until unsigned
counters passing zero were made common, and then caught it in 5 of 1000. A trip count
read as signed needs more than 2^31 iterations, which no `-O0` run can afford, so
`lit/optimization/closed_form_long_count.c` holds that one at `-O1` alone.

## LICM leaves integer constants alone

LICM ranked a constant last and still hoisted it where there was room. In a loop that
calls, that is a callee-saved register, pushed and popped on every invocation.

```
Ackermann          10.48M -> 8.40M cycles    -20%    47.8M -> 31.6M instructions
```

Skipping them only in loops that call gives the same, and leaves every `live` kernel's
code unchanged. Skipping them everywhere needs no special case and changes 14 kernels,
all within 1.7% but one. Over the changed codesize rows reloads fall 14.0% and
spills 3.9%.

**`byte_copy`'s -37% is where the code landed.** The same two builds moved by whole
16-byte steps:

```
moved by      0       16       32       48
before     21.2M    21.8M    21.3M    21.0M
after      13.2M    13.4M    20.0M    21.5M
```

Its compare loop has one `movzx` fewer. Why the loop runs at two speeds is not known.

## Loop headers were aligned by accident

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

## Dead instructions in the final stream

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

## Dead call elimination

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

## Inner-loop parameters that only forward the outer loop's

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

## A folded address took a register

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
One without an index is [folded everywhere](#a-field-reached-from-its-struct-in-every-block-and-a-movzx-on-a-chain-11-on-18-programs).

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


## Aligning loop headers to 32 or 64 bytes

Measured against 16 over the 24 `live` kernels, `compare_perf.sh` 3 rounds,
`LOOP_ALIGN` (`emit::align`, which also aligns functions and `.text`) the only
change:

```
32 vs 16  geomean +1.05%  12 faster, 12 slower of 24   branchy_filter +48.7%
64 vs 16  geomean +0.46%  10 faster, 14 slower of 24   branchy_filter +20.0%
```

`call_hot` (`-12%`) and `sort_search` (`-7` to `-9%`) gain at both; the rest is
the coin flip the 16-byte entry above describes, and `branchy_filter` decides
the geomean.

**`branchy_filter` shows the mechanism, and it is not the header's offset.** The
code is identical, shifted by `0x20`. At 16 its inner loop (`0x401120` to
`0x401159`, 22 instructions, 9 of them branches) straddles two 64-byte lines; at
32 the whole loop lands in the one line `0x401140` to `0x40117f`, and
`ic_oc_mode_switch.oc_ic_mode_switch` goes `23K -> 183K` and
`stalled-cycles-frontend` `0.45M -> 1.6M` at the same instruction count. The
sampled switches sit on the branches in that line. So a loop packed into *one*
64-byte region runs worse than the same loop spread over two, which reads as a
per-region op-cache limit (ops or branches per 64-byte region) the loop
exceeds; the exact Zen 3 limit is not confirmed here.

**Measured, then built.** Over the 72 binaries (24 kernels at 16, 32 and 64),
every hot 64-byte line holding 8 branches switched at 0.8 to 41 per kcycle and
every one holding 7 or fewer at 0.41 or less. AMD 56665 (section 2.9.1) gives
64 sets of 8 ways of 8-op entries and op-cache re-entry only at a branch
target, but no per-line limit; 8 is the measured one
(`emit::align::OC_BRANCHES_PER_LINE`).

Loop placement now pads each header onto its 16-byte boundary and then moves
the loop by whole 16-byte steps to the placement with the fewest branches past
that limit, summed over the lines the loop's body touches -- every branch in
those lines, the loop's own or not, since the op cache serves lines. The loop's
extent comes from `cfg::natural_loops`, so an arm laid after the back edge
counts.

```
at 16 (shipped)   geomean -0.23%  branchy_filter -6.2%, the other 23 within 0.6%
                  .text +3.3% over the 47 changed codesize rows, all padding
at 32 (control)   branchy_filter 8.6M -> 34K switches, 199M -> 133M cycles
                  state_machine  2.4M -> 1.1M switches, cycles not better
```

`state_machine` is the limit of placement: its out-of-line arms (`mov eax, K;
jmp back`) put 10 branches in one line by themselves, so no shift clears them.
Fewer branches is the fix there, not a better place for them.

**A loop holding a rare arm counted as too large to place.** A loop goes into one line when it fits one, and
what was measured against the line was every block of the loop. `sieve`'s scan runs 22 bytes per byte looked at, beside an arm and an
inner loop for each prime found, so it was left where it fell. By hand, the scan and the inner loop at every place in a
line (Zen 4, millions of cycles):

| scan starts at | inner loop at 0, 16 or 32 | at 48 |
|---|---|---|
| 0, 8, 16, 32 or 40 | 6.1 to 6.2 | 6.9 to 7.1 |
| 48 or 56, across two lines | 7.3 to 7.5 | 7.5 to 7.7 |

What counts now is the blocks that run every round, those that dominate each back edge. The 16-byte inner loop at 48 is
inside one line and still costs 14%: it ends with the line, and the code run once per prime starts the next one. No rule
is made of that. It turned up as a 20% loss from an unrelated change that moved `sieve` by 16 bytes.

## Several vectors a round in a loop of unknown length: 45% on `min_max`

`vectorize/repeat.rs` puts a loop of four vectors a round in front of the loop of one, with the same test against a bound
four vectors short. A largest or smallest is found among the four before the total is looked at, so that the next round
waits for one compare and blend in place of four.

```
cycles      min_max -44.8%  state_machine -13.4%  clamp -8.7%  sieve -1.8%  big_multiply -0.9%
            the rest unchanged
bytes       +12.8% over the changed codesize rows
```

Two vectors a round gave 39.5% on `min_max`, and four 8% more. Without a total to carry, what is saved is a test and a jump, so only a
body of at most two loads and stores gets the loop. For all of them it cost `particles` and `heat_grid`, of five each,
73% and 57% more bytes and changed no cycles. A body whose vectors share a load gets two a round.

Calls with few elements, in cycles for `a[i] = a[i] + b[i] * 4`:

| elements | 4 | 7 | 8 | 12 | 15 | 16 | 23 | 32 | 48 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| one vector a round | 10.4 | 10.4 | 10.4 | 10.4 | 13.4 | 10.4 | 15.9 | 15.4 | 20.9 | 38.4 |
| four | 10.4 | 12.4 | 10.4 | 10.9 | 14.9 | 10.9 | 16.4 | 15.1 | 19.4 | 33.4 |

Combining every total that way, sums too, cost `accum_pair` 11 reloads and 0.8%. `compile::reassociate` does it for the sums that limit
their loop.

## The position of the largest, in lanes: 67% on `best_position`

`if (v[i] > best) { best = v[i]; at = i; }` waits a compare and a `cmov` for the round before, 2 cycles a round. A lane
each for the best and its position takes both from one compare. Each lane keeps the first of equal values. On the way out
the lanes that hold the largest are asked which found it in the fewest steps from the start: steps and not positions, so a counter that runs down or
past the sign needs no case of its own (`vectorize::reduce::first_position`).

```
cycles, millions   before 21.4   one vector a round 10.7 (by hand)   four 6.7   gcc 21.2   clang 14.3
```

clang branches in three rounds of four, which this kernel's data predicts well.

The way out is about 40 instructions. Cycles a call by length:

| elements | 1 | 3 | 5 | 8 | 12 | 17 | 24 | 33 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| scalar | 5.4 | 6.4 | 8.5 | 13.0 | 19.7 | 26.8 | 37.2 | 51.3 | 109.9 |
| vectors | 13.5 | 15.5 | 16.5 | 19.5 | 22.5 | 21.6 | 28.0 | 32.7 | 57.0 |
| vectors from 16 elements | 6.5 | 7.4 | 9.5 | 13.9 | 21.5 | 22.7 | 28.5 | 32.9 | 56.4 |

A loop that takes an equal value too (`>=`) has the last position. It stays scalar: a lane that found nothing cannot be told from one that found
the lowest value there is.

## Two vectors that share a load, and what stood in the way: 12% on `heat_grid`

`from[at + 1]` of one vector is `from[at - 1]` of the next. A loop whose loads are exactly one vector apart now does two
vectors a round and loads the common one once (`repeat::shared_loads`). The entry checks then ask that the stores miss both
vectors, and a load behind a store of its round is not shared. By hand that was worth 8%. Built, it first cost 10%:

```
before                                                        12.60M cycles   69.4M instructions
two vectors, the load shared                                  13.80M          73.1M
the later loops start from the earlier one's pointers         13.10M          63.1M
the second bound derived from the first                       12.76M          62.5M
no flags hoisted out of loops                                 12.42M          60.7M
one base for all three loops, distances kept out of them      11.14M          57.5M
by hand                                                       11.61M          59.2M
clang -O2                                                     12.08M          52.6M
```

The wide loop was as fast as the hand-written one from the start. What cost was around it. A row is 46 cells, so the
loops are entered once for every 11 rounds, and each computed its addresses from the counter again.

- `lsr::start_from_pointers` enters a loop with what the one before it held. Only the later loop is rewritten. As an equality in
  the e-graph the address and the pointer are one class, extraction has one form for a class, and it chose the form
  with the counter for the earlier loop too, where the counter does not exist yet.
- The bound of the one-vector loop was a second chain of three compares over the overlap checks. It is the wide bound plus a
  constant (`Counter::bound_past`). Taking the chain out by hand gained 1%. What it cost was the three
  registers its inputs held through the wide loop: 2.6M reloads, and six times the loads held up by a store.
- LICM hoisted comparisons. Flags do not leave their block, so they were dead `cmp`s that kept their operands alive.
  83 of the codesize rows lost instructions with this and the item before the last.
- `lsr::group_by_base` takes the address that serves the most accesses as the one the others are a distance from. It was the
  first in the graph, the load in one loop and the store in another.
- A distance hoisted as `d * 8` is read as `d` by an address that scales it. `dce` dropped the root nothing read, and `d` was
  computed every round (`dce::still_read`).

The rule `(a + b) - a = b` (`algebraic::cancellation`) is what makes the distances of two loops the same value.

**A spill that frees nothing.** `split::victims::relieve` reloaded a value at its uses in the crowded block, also when a later
block read it. It then stayed in its register to the end of the block, and the next round chose it again: one test stored
`n` to 45 slots in a row. A value that outlives its block now leaves at every use. Only 5 of 1210 programs changed, one
of them from 89 spills to 33.

**Where the checks of a shared load decide.** Two different pointers never get there: the ranges of one pair of pointers are merged
to one interval, which holds every distance that would hurt. It takes one pointer, as `p[i + 4] = p[i] + p[i + 4]`, or a read of
`p[i]` behind a store to it. `gen_index.py` makes both on purpose, since chance seldom does.

Over the 40 kernels `heat_grid` is -11.6% and the geometric mean -0.12%, the rest within noise. Over the codesize rows that
changed: instructions -1.2%, reloads -19%, spills -62%. Stencils grow by about 20 instructions for the loop in front. Folding the
second store's address into it (`lea rbp,[a+b]` and `[rbp+0x10]`) was timed by hand and changed nothing.

## A search that leaves early runs one round a cycle: `early_exit`

`x1.51` against clang and `x0.62` against gcc. The scan is eight instructions a round, among them a register copy and a second counter
that goes up with the first. By hand, millions of cycles:

| form | cycles | |
|---|---|---|
| as it is | 49.69 | |
| the element compared in memory | 48.73 | -1.9% |
| one counter | 49.82 | +0.3% |
| both | 48.61 | -2.2% |
| both, two rounds a jump | 47.57 | -4.3% |
| both, four rounds a jump | 36.22 | -27.1% |
| clang, four rounds a jump | 35.82 | -27.9% |

A taken jump each cycle is the limit, so three fewer instructions of eight gain 2%. What is left is copying a scalar loop's body, which is
one of the decisions in the notes.

## If-conversion of value-only branches

A branch whose arms do nothing but pass the join a value that already exists --
a constant, a parameter, an earlier load's or call's result -- becomes one jump
passing a `Select` (`compile::ifconv`), and isel makes it a `cmov`. Innermost
`if`s only: the outer arm of a nested one passes the inner `Select`, which is a
computation, from behind the inner join.

```
cycles      geomean -0.14%  state_machine -3.8%, the other 23 within noise
            (pointer_chase +3.7% on byte-identical code: run-to-run spread)
O1 rows changed, totals: insts -0.41%  bytes -1.22%  spills -5.18%
            reloads -4.33%  copies +12.1% (a cmov is two-address)
```

**It exposed an allocator defect, fixed separately.** `args` seed 19 stopped
compiling: a loop converted to four `cmov`s over 13 loop parameters left the
colouring a 15-clique (budget 14) while the splitter counted 14. The clique was
built by coalescing -- function parameter `p0` merged with the parameters of
several loops into one group of degree 84 -- but the over-budget VReg was a
singleton, and uncoalescing undid only the merges that built *its* group, so
the first retry had nothing left to blame. Uncoalescing now widens to every
group in the clique around an unplaced VReg, and only in the allocator's final
call: in a probe the splitter gets another round first, which on `pressure`
seed 22 is 33 copies cheaper than undoing 41 merges. Without if-conversion the
fix changes nothing on any corpus. The program is `corpus/fixed/args-seed19.c`.

## A branch on a materialized condition

C has no boolean type, so `x = a < b; if (x)` and every `&&`/`||` operand reach
the IR as `select(a < b, 1, 0)` tested against zero: `setl; movzx; test; jne`
between the compare and the branch, on the path a mispredict waits for.
`compile::branch_cond` points such a branch at the select's own flags, and an
algebraic rule (`select_of_materialized_condition`) does the same where the
tested value feeds another select, so `(a < b) != 0 ? 1 : 0` is one `setcc`.
Both use `egraph::algebraic::tested_condition` for the polarity.

```
cycles      geomean -1.04%  sort_search -19.5%, nothing slower past noise
O1 rows changed: insts -9.3%  bytes -7.2%  copies -13.1%, all 12 better
```

`sort_search`'s insertion sort runs `while (j >= 0 && a[j] > key)`, whose exit
is data dependent. The `&&` join that remained was fixed where it came from;
see the next entry.

## `setcc` arithmetic for a select of two constants

`Select(c, K1, K2)` given `K2 + (K1 - K2) * zext(setcc(c))` beside its `cmov`,
for extraction to choose: `c ? 1 : 0` becomes `setcc; movzx` where the `cmov`
form loads both constants. Measured on top of the materialized-condition fix:

```
cycles  geomean +0.21% / +0.17% (3 and 5 rounds)  sort_search +1.46% / +2.71%
O1 rows changed: insts -2.0%  bytes -4.1%  copies -7.6%
```

`sort_search` is the only `live` kernel it changes, and statically it is better
there (bytes -5.2%, reloads 38 -> 35) while running slower. **The cost model
cannot see why.** Extraction sums per-node costs, so the `cmov` form is charged
for two constant loads that run off the critical path, while `setcc; movzx`
sits on it: the `&&` join tests the value right after, and a mispredicted exit
waits two dependent instructions instead of one. Reopen with a cost that
distinguishes latency on a dependence chain from work beside it.

Two things it needed that are worth keeping: `asm/carry_mask.c` and two
`codegen_checks` tests pin `cmov` for a 0/1 select and would move to `setcc`;
and `isel::carry_mask` follows only the *first* extension node in a class, so
once a class holds `zext(select)` and `zext(setcc)` it can miss the `sbb` -- it
has to try every extension.

## `&&` and `||` in a condition are branches, not a value

tinyc lowered `a && b` the same way in a condition as in `x = a && b`: a join
receiving `0` or `b` read out, and a branch on the joined value. The backend
cannot thread that join in general -- its other parameters (`j`, `key`) are named
directly by the blocks it branches to, so an edge bypassing it leaves them
unwritten, and fixing that is SSA repair over the e-graph. The shape was the
frontend's, so the fix is too: `FnCtx::compile_cond_branch` lowers `&&`, `||`
and `!` as control flow wherever a statement or `?:` branches on a condition,
as C defines them and as gcc and clang do. A value-context `&&` is unchanged.

```
cycles      geomean -0.92%  sort_search -18.8% (on top of the entry above)
O1 rows changed: insts -10.3%  bytes -9.0%  copies -17.2%
O0 rows changed: insts -11.0%  bytes -11.5%  spills -13.1%
```

A jump-threading pass was written first and removed: with conditions lowered
as branches no corpus program reaches it, and the one shape left (`ok = a && b;
if (ok)`) is the one its parameter rule refuses.


## The call-crossing budget counts the registers the allocator has

`split::plan_splits` allowed 5 GPR values to live across a call where the
allocator has 6 callee-saved registers once RBP is free: it took all 9
caller-saved registers from a budget of 14 that already excludes R11. The
budget now subtracts `coloring::allocatable_caller_saved_gprs`, the list the
allocator itself hands out. `call_hot` had reloaded `seed` from its slot on
every iteration with RBP unused.

```
cycles      geomean -0.09%, inside the noise; 2 of the 24 live kernels change
O1 rows changed, totals: insts -0.48%  bytes -0.69%  spills -4.59%
            reloads -7.17%  copies +2.08%
```

`call_hot` itself reads `+0.03%`: the reload was one load per call and nothing
in the loop's recurrence waited on it.

It exposed a wrong answer at fuzz `args` seed 112: `spill::SpillPlacement`
kept one definition per VReg, so a constant coalesced with the add that updates
it was rematerialized as the constant (`fuzz/corpus/fixed/args-seed112.c`).


## A short outer loop unrolled for its stride

`compile::unroll` makes one copy of an outer loop's body per iteration when at most eight
run and a loop inside steps by the outer counter (`i = i + stride`) or multiplies by it
(`a[i * stride]`). Each copy then has a constant stride. `array_stride`'s four rounds become
strides 1 and 2, which the vectorizer takes, and 3 and 4, which stay scalar.

```
cycles        array_stride -31.2% (5 rounds); the other 23 kernels are the same code
              at four code positions: -30%  -22%  -56%  -14%
instructions  101M -> 64M; clang 27M, and x2.1 fewer cycles
```

An outer loop that only repeats its inner one is left alone: a copy per round would add
code and tell the inner loop nothing. The pass runs after SCCP because a counter threaded
through the inner loop's header is not recognized as one before it.

## A short inner loop unrolled away

`compile::unroll` also takes an innermost loop of at most 16 iterations when it is the only
loop in the one around it. `bitscan`'s `for (b = 0; b < 16; ..) bits += (w >> b) & 1` becomes
16 terms of one sum and the loop over the words is vectorized, with right shifts in lanes.

```
cycles    bitscan -53.3% (5 rounds; -50% to -60% at four code positions); the other 23 kernels are the same code
          against clang -O2 x2.19 -> x1.02
beside the kernels, millions of cycles
          a 12-round shift-xor hash per element     317 -> 63
          a bitwise CRC-32, not vectorized          155 -> 112
          4 products per element, through pointers  169 -> 149
          4 products per element, local arrays       52 -> 51
```

**The last line was 52 -> 94 at first.** Those nests were already done four outer iterations
at a time by `vectorize::outer`, which reads `x[k]` once for all lanes. Unrolled, the flat
vectorizer met `x[0]`, an address that does not move, and refused the loop. It now reads such
a load once and splats it, as the outer one does.

## Vector bodies copied behind one test

**-3.4% over the 24 kernels, once three flaws in the copies were gone; -0.4% with them.**
What it is worth in clang's code: `array_stride` with its strides written
out by hand, compiled by clang with one thing changed at a time by `#pragma clang loop`,
millions of cycles:

```
one vector per test, strides 3 and 4 scalar        13.0   (blitz 13.3)
  the fill's body copied 4 times                    9.5   -27%
  strides 3 and 4 gathered into vectors            10.4   -20%
  stride 1 and 2 bodies copied 4 times             10.7   -18%   (8 times: -16%)
  a second accumulator for strides 1 and 2         11.6   -11%   (four: -6%)
  fill x4, 4 accumulators, 3 and 4 gathered by 2    6.4   -51%   (clang by default: 6.4)
```

The copying alone in blitz (`vectorize::repeat`, loops of constant length), 3 rounds: up to 2 copies -0.41%, up to 4 -0.38%, up to 8 +6.5%. `mixed_width` gains 9% at 4,
`branchy_filter` loses 12% at 2 and at 4. `array_stride` itself gains 3% to 8%. The emitted
code says why: the copies' loads are all scheduled first and spill the constants, each copy
computes its address apart, and `i * 7` is redone in every copy.

Against the same reference, each fix on top of the last:

```
                                                     geomean   array_stride  branchy_filter
copies alone                                          -0.38%       -3.2%         +12.0%
+ offsets into displacements, one x * K for all       -2.41%      -19.4%          +8.3%
+ a value does not sink past two of its operands      -3.39%      -19.8%         -12.4%
the fixes without the copies                          -0.60%       -3.1%          same code
```

Also `call_inlinable` -11.5%, `mixed_width` -8.9%, `byte_copy` -6.3%, `state_machine` -5.7%,
`bitscan` -5.5%. **Up to 8 copies loses**: 1% to 4% better on four kernels, `call_inlinable` +15%,
which has more constants than registers. Instructions grow 19% over the programs that change.

**`zext(x + K) = zext(x) + K` as an equality of values lost**: 5 of 5 changed programs got
longer, since a loop wants `x + K` for itself as its next counter. Said only inside an
address (`addr_mode::extended_sum`), it changes 4 programs.

## Strides no shuffle covers, gathered

**`array_stride` -24.5%, `accum_pair` -16.1%; the other 22 kernels compile to the same code.**
A load at a stride no interleave covers is made a lane at a time, `movss` into a vector
register each, and joined by two `punpckldq` and a `punpcklqdq`. A counter may step by up to
8, where it was 1 or 2. `accum_pair` has no gather: its records of four needed only a
counter stepping by 4.

Cycles of a loop over 1200 elements against the scalar loop it replaces:

```
one int per 3, 4, 5, 6, 8 elements       0.48  0.52  0.46  0.46  0.45
two of 3, three of 3, four of 5          0.54  0.53  0.52
one long per 3, per 4                    0.51  0.50
one of 3 with a multiply, add and mask   0.39
3 million ints, every 3rd, every 8th     0.72  0.96
```

None of the shapes timed was slower, so there is no price for it. A sum of every third int
goes from 1.36 cycles per element to 0.66.

**Taking the inner loop first cost `matmul_rt` 48%.** Down a matrix column the inner loop
gathers, and the loop around it, which reads whole rows, is refused once the inner one is a
vector loop. A loop that has to gather therefore waits until every other loop had its turn.
A matrix product that stores nothing cannot be done by its outer loop, and gathers: -20%.

The first version loaded each lane into a general register. `emit::mem_fold` now makes the
load and the `movd` one `movss`, unlike a load folded into arithmetic, which gained nothing.

## Loop specialization by state

`compile::specialize` copies an innermost loop once per value of a header
parameter that only ever holds constants. In a copy the tests of the state are
decided, so an arm jumps to the next state's code and the branches left are the
ones that read input.

```
cycles      geomean -2.33%  state_machine -42.0%; one other of the 24 kernels
            changes code (tail_recursion, -0.2%, from the reserve below)
vs gcc -O2  state_machine x1.77 -> x1.03   geomean x1.125 -> x1.104
compile     +2.7% on the 6048-line big.c, which has no such loop
```

Threading the C source by hand had given about -30 to -40%. The pass's first version read `+127%` on compile time: it derived the loops, the
predecessors and the dominators again for every loop header.

Machines entered in more than one state are refused, because their copies form
an irreducible loop.

**The call-crossing budget is a clique, and a colouring can need one more.**
Values joined by coalescing and registers the ABI fixes are not in the count,
so a function with six values across a call could fail to colour with nothing
for the splitter to relieve, and `-O1` reported a pressure overshoot (`state`
seeds 42, 177 and 512 in `fuzz/corpus/fixed/`). A colouring that fails after an
empty plan now sends the splitter back with one callee-saved register held in
reserve. A fixed budget of five compiled the same programs and gave up the
register everywhere.

```
fuzz state  1498 -> 1500 of 1500 compile
O1 rows changed, totals (both changes): insts -2.04%  bytes -2.75%
            spills -17.65%  reloads -5.06%  copies -3.45%
```

### CoreMark's machine: 14.8% of the whole program

`core_state_transition` was refused twice over. It returns its state, which is read where two ways out
have already met, and its copies come to 78 operations against a limit of 64. The loop's values now get
their parameters in front of the first block after the loop that every path to the read goes through. The
limit also accepts copies that add at most 32 operations to the loop they replace, which had 58 here.

```
coremark, whole program   3551M -> 3027M cycles   the source threaded by hand: 2952M
text of core_state        1728 -> 2101 bytes
```

- Without any limit 28 loops of the outside programs are copied. Most hold a flag that decides one branch, and double:
  qbe's `parserefl` 341 to 694 operations, SQLite's `constructAutomaticIndex` 61 to 116. With it, CoreMark's and one of
  zstd's change (113 to 112).
- A limit of half as much again as the loop fitted CoreMark and refused the same machine written with `&&` for `&`.
- The digit test, `((c >= 48) & (c <= 57)) ? 1 : 0`, as one unsigned compare: 3% fewer instructions and no fewer cycles, measured
  before the machine was copied.


## A step added in four parts hid the counter: 10.2% on `struct_fields`

Its update loop holds four vectors a round, and took 1540 cycles against gcc's 1226. By hand, on the whole kernel:

```
lanes stored with `movd [m], xmm`                 -8.1%
copies 2 to 4 step the first one's pointer        -4.4%
both                                             -10.6%, gcc's speed
```

- **The pointer.** `vectorize::repeat` leaves the counter's next value as `(((i + 4) + 4) + 4) + 4`, and
  `indvar::increment_of` read a single addition. No loop pass found a counter in any repeated vector loop. It now adds
  the parts up.
- **The store.** `mem_fold` turned a load and a `movd` into `movss xmm, [m]`, and nothing did the reverse.

**Finding the counter alone made `byte_copy` 74% slower.** `lsr` left `[base + i*4]` to the encoding and made a pointer
for `[base + (i + 4)*4]`, which the encoding holds too, in its displacement, when `i + 4` cannot wrap.
`is_addressing_mode` now says so, and only addresses with a larger scale get the pointer.

The 74% came from elsewhere in that kernel: other registers left a redundant `movzx r10, r14b` in a loop that compares
two arrays of bytes. Patched in the binary, cycles for 13.4M rounds:

| in place of the `movzx` | cycles, whole program |
|---|---|
| the loop without it, as before | 20.7M |
| a `nop` | 21.1M |
| `mov r10d, r14d` | 25.1M |
| the `movzx` | 35.1M |
| the `movzx`, its result unread | 35.0M |

The loop is two loads and four arithmetic operations, counting a compare and its branch as one. AMD's guide for Zen 3
allows four arithmetic operations in a group of six, so it leaves in one cycle. The `movzx` is a fifth: every round
takes a second cycle, whether or not anything waits for the result. A copy needs no arithmetic unit and a `nop`
nothing at all.

```
cycles      struct_fields -10.2%; 5 of 40 kernels changed, the others within 0.5%
codesize    changed programs: -O1 insts -1.3%  bytes +0.2%  reloads -25%
```

## Division by a constant: 12.8% on `struct_fields`

Nothing turned `x / 10` into a multiply: every division whose divisor was no power of two ran `idiv`, and so did
`x / 8` and `x % 8` on a signed 32-bit value. No kernel but `int_divide`, whose divisor is a variable, had been
looked at for it. `egraph::divide` gives the class the multiply, and cost picks. Cycles a round of a loop that
waits for its own quotient:

| divided | `idiv` | now | gcc -O2 |
|---|---|---|---|
| `int / 7` | 14.9 | 9.3 | 11.3 |
| `int / 10` | 14.7 | 9.3 | 9.3 |
| `unsigned / 7` | 15.3 | 7.5 | 11.6 |
| `unsigned / 10` | 15.2 | 7.6 | 7.6 |
| `long / 10` | 18.3 | 9.3 | 9.3 |
| `unsigned long / 7` | 18.3 | 11.3 | 11.4 |

The unsigned 7 is where a 32-bit multiplier needs 33 bits. gcc makes up for the lost bit with a subtraction, a
shift and an addition. A 64-bit multiplier has room for it, so the high half of one `mul` is the quotient.

```
cycles      struct_fields -12.8%  particles -2.5%  read_numbers +0.9%; 35 of 40 kernels same code
codesize    -O1 insts +0.5%  bytes +0.2%  spills -27.0%  reloads -28.3%
```

The spills go because `idiv` takes RAX and RDX and wants its divisor in a third register.

A 64-bit constant below `2^32` is loaded by the 32-bit `mov`, 5 bytes against 7 or 10.

## A CRC's bit loop from two small tables: 2.2 times

clang recognizes a CRC and reads each byte's eight steps from a table of 256 entries.
`compile::xor_tables` proves instead that a chain is linear in the bits of one value, and reads it from
at most two tables of 16. By hand, cycles a call of `crc_bits`' function:

| form | tables | 480 bytes | 16 bytes | 16 bytes, L1 flushed |
|---|---|---|---|---|
| eight steps | | 11983 | 377 | 327 |
| the same with `test c, 1` for `and; test` | | 11964 | | |
| the same with the carry of the shift and `cmovc` | | 11972 | | |
| the same with `sbb` for a mask | | 15783 | | |
| one table of 256 | 1 KB | 3744 | 83 | 151 |
| **two tables of 16** | 128 bytes | 4273 | 109 | 94 |
| one table of 16, twice in a row | 64 bytes | 7107 | | |

So no better instruction for a step helps: the steps wait for each other. The small tables lose 14% to
the big one on long inputs and win when the cache is cold. Emitted, in millions of cycles, at 30 arguments:

```
                    steps   tables   gcc -O2   clang -O2
crc_bits             8.49     3.83     10.92        3.22
CRC-16, 400 bytes   21.70     5.20     10.80        4.32
CRC-16, 4 bytes     10.14     5.31      8.12        2.01
```

When it pays, a CRC-32 of k steps a byte, cycles a byte:

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| steps | 7.4 | 10.4 | 13.4 | 16.4 | 19.4 | 22.4 | 26.2 |
| tables | 8.2 | 8.2 | 8.2 | 10.3 | 10.3 | 10.3 | 11.1 |

A step waits for three operations, so 3 steps against one table is where it starts to win. The pass asks for
a chain half as long again as the lookup, since these tables were always in the cache.

The table's address is an operand of the lookup before the rewrite, so that LICM hoists it: with the
`lea` left in the loop `crc_bits` took 3.91.

**A narrowing is free.** The 16-bit CRC kept its branches, because if-conversion counted each `Trunc` as
an operation it would have to run on every path. It reads the low part of a register. Uncounted, only
`ternary_result_type.c` changes besides the CRCs.

## A CRC step that carries its byte: 28.5% of CoreMark

CoreMark's `crcu8` shifts the byte along beside the remainder, eight rounds with no loop around them, so
the unroller left it and `xor_tables` had no single source. `compile::linear_loop` lays everything the loop carries side by
side in one word. A round is then a map of that word's bits, and applied eight times it gives the result. The byte and the low half
of the remainder contribute alike, so the two are xored first and two tables of 16 do.

| CoreMark, whole program | Mcycles |
|---|---|
| copies per state only | 3003 |
| the step by hand as gcc has it, eight rounds of shift, xor and mask | 14% less, before the copies per state |
| **two tables, by hand** | 2138 |
| two tables, by the pass | 2164 |

With both changes CoreMark takes 2164M cycles from 3525M: `x1.00` of gcc from `x1.64`, `x1.25` of clang from `x2.04`. The object of
`core_util` goes from 1283 bytes of text to 899. No other outside program has the shape.

## A total kept behind a pointer: 7.7% of CoreMark, 4 times for doubles

`*at = *at + a[i]` loaded in each round what the round before had stored. `compile::carry` took only addresses that move with the
loop, and only first loads inside a stack slot. It now takes an address that stays too, and puts the first load behind the
loop's own test where nothing else shows it is safe.

**Only the load has to go.** With the store left in the loop memory is right at every moment, so nothing has to be known about
what else overlaps it. gcc removes the store as well in CoreMark's matrix products, by the rule that a store of an `int` leaves a `short` alone:

| CoreMark by hand, Mcycles | |
|---|---|
| load and store every round | 2177 |
| store every round | 1993 |
| neither | 1967 |

By the pass 2208 to 2037, `x0.92` of gcc. Twelve other outside programs were timed, most with a file that changes, and
stay within 1%. None of the 40 kernels changes.

**What the wait costs depends on the type.** 60 million rounds, Mcycles, by hand:

| loop | load and store | store alone | gcc -O2 | clang -O2 |
|---|---|---|---|---|
| `*at += a[i]`, doubles | 721 | 181 | 181 | 181 |
| `*at += a[i] ^ i`, an `int` from `short`s | 111 | 86 | 103 | 22, in lanes |
| `g[i] = (g[i] + g[i - 1]) & 1023`, `int`s | 122 | 121 | 120 | 81 |

A round with an integer load of what was just stored takes 1.8 to 2.0 cycles on Zen 4, less than one trip through the store queue, so the
processor hands the value on without it. A double takes 12 cycles: 3 for the addition and 9 for the way through memory.

## Floats in lanes: 3.5 times on `particles`

Loops that store floats, and nests with one float total per element, run in `FloatLanes`. Millions of cycles:

| kernel | scalar | lanes | gcc -O2 | clang -O2 |
|---|---|---|---|---|
| `particles`, two `if`s a round | 11.1 | 3.15 | 10.2 | 3.25 |
| `heat_grid`, a stencil of doubles | 6.52 | 5.01 | 6.28 | 4.28 |

`y[i] = y[i] + a * x[i]` through two pointers, so with the overlap check on entry, against
the scalar loop:

| elements | 2 | 4 | 8 | 16 | 64 | 512 |
|---|---|---|---|---|---|---|
| `float` | 0% | -19% | -58% | -79% | -88% | -90% |
| `double` | +8% | -15% | -58% | -74% | -79% | -81% |

clang's loop does two vectors a round and takes 25% fewer cycles than ours from 64 elements on.

**What a comparison means for a NaN decides the instruction.**

- SSE2 has a mask for `<`, `<=`, `==` and unordered. The flags `ucomiss` leaves also state the
  opposites, which hold for a NaN, so those take the same mask and swap the two values.
- `minps(a, b)` is `a < b ? a : b` exactly, NaN and zeros included, and `maxps` is the same for `>`.
  With `<=` in place of `<`, the other of two zeros is picked, so those keep a mask.
- No float operation commutes. Of two NaNs, x86 returns the first operand.

**What the tests missed at first.** Taking `minps` for `<=` passed 300 programs: the only
difference is the sign of a zero, so a quarter of `gen_float.py`'s programs now hold mostly zeros.
Taking `!(a <= b)` for `a > b` passed as well. A unit test compares every condition code
with every pair of a NaN, both zeros and two numbers. `BLITZ_VERIFY=run` had to learn that a
smaller or larger one returns its operand's NaN as it is, where arithmetic makes one.

## Both children loaded and one picked: 14% to 62% on a search tree

A search tree's step loads the left or the right child behind a comparison no predictor
learns. If-conversion now loads both and picks one (`ifconv::each_allows_the_other`):
`tree_walk` 48.1M to 38.3M cycles, `x1.28` to `x1.02` against gcc, which does the same.
clang keeps the branch and takes 49.4M.

The differences from gcc's code, applied by hand to blitz's assembly one at a time:

| change | cycles |
|---|---|
| gcc's `find` in place of blitz's | -20.5% |
| the `cmov` in `find` alone | -21.1% |
| gcc's `main`, or its `weigh` | -1.8%, +0.9% |
| one `cmp` where `==` and then `<` test the same two values | -0.1% in `find`, +0.1% in `main` |
| `placed` not tested again where its value is known | -1.2% |

**The repeated `cmp` is worth nothing** and is left alone.

The choice steers the walk, which is what the speculation guard refuses, so it was timed
where a branch should win too. `find` alone over trees whose nodes lie in random order:

| tree and keys | `cmov` against the branch |
|---|---|
| 15 to 65535 nodes, random keys | -50% to -62% |
| 1M nodes, random keys | -21% |
| 8M nodes, random keys | -14% |
| 511 nodes, keys in order | -19% |
| 511 nodes, the same key every time | +3.1% |
| 1M nodes, the same key every time | +6.5% |
| a list: 512 nodes, always to the right | +31% |

A right guess runs ahead to the next node, and a tree far out of cache was expected to
favour that. It does not: half the guesses are wrong. A tree that has become a list does lose.

What makes the second load safe is the first. An access says which object it is a part of
(`EffectfulOp::Load::within`), and whichever arm runs, its load shows the other field can be
read at that moment. No fact has to outlive a call or a `free`.

## A speculation budget of 2, once `cmov` stopped costing copies

`call_hot`'s `mix` kept a branch because its arms cost two speculated operations
against `ifconv::SPECULATION_BUDGET` of 1. Raised to 2 it converted, `call_hot`
won and `call_inlinable`, the same function inlined, lost 14.5%. The speculation
was not what lost: each select came out as

```
sub r8d,eax ; mov ecx,r8d ; mov eax,edx ; cmovg eax,ecx
```

with both sources dying there. Two defects, neither about if-conversion:

- `Op::two_address_src` did not name `cmov`, so its result was never offered its
  false operand's register. It is now, or the true one's with the condition
  negated (`Op::swapped_two_address_src`).
- The flags `Proj1` of a pair was scheduled after its `Proj0`, keeping the pair
  VReg live across the copy out of it, so the two interfered. Flags exist from
  the instruction that writes them, and the scheduler emits their projection
  with it.

```
copies fixed, budget 1      geomean +0.08%, nothing past noise (5 rounds)
budget 2 on top             geomean -1.20%  call_hot -18.0%  branchy_filter -9.9%
                            call_inlinable -3.3%  mixed_width +6.0%
budget 3 on top of 2        geomean -0.07%, one kernel's code changes, within noise
O1 rows changed, totals     insts -2.93%  bytes -1.68%  copies -14.56%
```

`mixed_width` pays for a branch that predicted well; its loop is now the shape
gcc emits for it.


## Return-tail duplication

An arm laid out of line jumped back to a join holding an instruction or two and
the return. `jumps::duplicate_return_tails` copies the join over that jump
when it comes to 16 bytes or less, epilogue included.

```
cycles      call_hot -12.1% (9 rounds); the other 23 kernels emit the same code
call_hot    instructions -9.36M  taken branches -9.36M  mispredictions equal
O1 rows changed, totals: insts +0.67%  bytes +1.94%
```

One jump fewer per call that takes the arm, and nothing else changes: the
function still branches where gcc uses a `cmov`.


## No stack adjustment without a returning call

RSP is aligned to 16 for a call that comes back. A leaf function, or one whose
only calls are tail calls, has none, so it no longer brackets its body with
`sub rsp,8` / `add rsp,8`. `tail_call::tail_calls` decides before the frame is
laid out, which is what lets the frame ask.

```
cycles      tail_recursion -7.5% (9 rounds); the other 23 kernels emit the same code
O1 rows changed, totals: bytes -13.80% over 28 rows, 26 smaller and 2 larger
```

The two larger rows are `arrays/param_decay*.c`, which used to tail-call with a
pointer into the frame they had just freed.


## What clang has that blitz has not: 45 builds of four programs

`clang -O2` 23.1 with one pass left out at a time (`-mllvm -opt-disable=<pass>`), on Zen 4. `stb_image`, `lodepng`, `tweetnacl` and `quickjs` are
where it was furthest ahead: 31%, 19%, 28% and 35%.

| clang without | stb_image | lodepng | tweetnacl | quickjs |
|---|---|---|---|---|
| inlining | +19.2% | +11.3% | +1.4% | +112% |
| loops written out in full | -3.2% | +1.5% | +67% | |
| knowing the C library's functions | +11.9% | +1.3% | -2.8% | +1.9% |
| the test at a loop's end | +4.7% | +11.2% | +78% | -0.4% |
| strict aliasing | +0.2% | -0.4% | 0 | -0.8% |

**Unrolling is worth 1.1% over all 18 programs**, and `tweetnacl` is nearly all of that (+85% without any). It makes minimp3 26%, zstd 6% and bzip2 6%
slower in clang's own code.

**`abs` and `fabs` were calls.** blitz left 27 calls of `fabs` in quickjs and 11 of `abs` in stb_image, and clang none. `compile::memory_calls`
now writes out `abs`, `labs`, `llabs`, `fabs` and `fabsf`: stb_image -7.5%, kissfft -2.9%, cjson -2.6%, quickjs -0.9%, wren +0.5% (noise).

Sums that clang puts in vectors and blitz does not, 20000 times 3900 bytes, in millions of cycles:

| loop | blitz | clang | gcc |
|---|---|---|---|
| `sum += (signed char) p[i]` | 79 | 27 | 79 |
| the same of the absolute value | 169 | 31 | 151 |
| `l[i] = z[i] - ((z[i - n] + z[i - s]) >> 1)` | 22 | 12 | 172 |

## Array loops hid four defects that every other gate passed

`gen_index.py` builds loops over local arrays with subscripts with and against
the counter, then hands the arrays on in tail position. On the compiler before
the fixes 682 of 1000 seeds failed; on the one after, none.

- A tail call freed the frame and passed a pointer into it.
- `a[n - i]` went into lanes as if it followed the counter: wrong order, and
  elements outside the array. Such an access is now refused; reading it would
  take a lane reversal (`pshufd`) and an address at the other end.
- The vectorizer made a `BlockParam` node for an induction vector it then did
  not add. Strength reduction gave the free position to its pointer, two nodes
  named one parameter, and the loop read through an unwritten register. The node
  is made on first use now, and `EGraph::memo_insert` asserts that two nodes for
  one position have one type.
- `x / x` asked for its divisor outside RAX and RDX while exempting it as the
  dividend, and the checked build panicked.

`BLITZ_VERIFY=1` names the third on the unreduced program ("reads RAX on a path
where nothing writes it") and is silent on the first two, which are wrong values.


## `movzx` for `x & 255` and `x & 65535`

gcc writes both masks as `movzx`, where blitz emits `mov` and a six-byte `and`.
Offered as an equal form in `isel::alu_imm`, with `movzx` priced at its real
three bytes (at four it ties and the `and` wins):

```
cycles  geomean +0.62% (5 rounds)  call_inlinable +12.1%  byte_copy +3.6%
        call_in_pressure -3.9%
O1 rows changed: insts -0.30%  bytes -0.38%  copies -2.16%
```

`call_inlinable` lost with one instruction fewer in its loop; why was not
established. The gap to gcc there is elsewhere. Rewriting the C by hand:

```
                                       cycles   (5 runs each, best of 3)
as written                             43.2M
`& 1023` dropped (value <= 828)        42.7M
`i * 7` as a running sum               39.2M
both                                   38.1M    gcc -O2 on the original: 38.0M
```


## A total masked where it is read: 5.9%

`acc = (acc + n) & 65535` holds the mask on the chain every iteration waits for.
`compile::mask_sink` carries the plain sum and masks the readers. Editing the C by
hand first gave the ceiling per kernel, on the same compiler:

```
                  by hand   the pass
early_exit         -42.6%    -42.3%
tail_recursion     -40.5%     -0.1%   masks in call arguments, no loop in the IR
accum_pair         -28.7%    -28.6%
mixed_width        -23.6%    -23.2%
call_inlinable     -19.3%    -16.6%
call_in_pressure    -9.1%    -10.7%
bitscan, call_hot, histogram, int_divide, matmul_rt   under 0.5% either way
geomean over 24 kernels      -5.87%   compile time (big.c) -1.6% instructions
```

Instructions fell 0.9% over the changed rows, so nearly all of it is latency:
`int_divide` lost 11% of its instructions by hand and no cycles, because the
divide is what it waits for. `call_in_pressure` needs its totals' starting values,
`(x & 127) + 1`, known to fit the mask before the rules have run, which is why
`indvar::largest_value` works bounds out from the arithmetic.

The kernels mask to stay clear of signed overflow, which is not how most C is
written, and `gcc -O2` leaves the mask in the loop. Read the total against gcc with
that in mind.


## Joining a block with the only one it leads to: x0.977 over the 40 kernels

tinyc puts a loop's step in a block of its own, and ordering works one block at a time, so the step could never
run before the body's last store. `compile::block_join` makes such a pair one block.

```text
blend_pixels  -44%    mixed_width -12%    transpose -8%    call_in_pressure -3%    global_random -3%
funnel_mix    +11%    big_multiply +3%    everything else within 3%
size, over the tracked programs:  spills -13.5%   reloads -15.7%   instructions -1.2%
```

**On its own it was worth 0.9%**, with five kernels 5% to 14% slower. The boundary had been hiding three
mistakes in the ordering, each now a rule:

- A value is stepped after the last read of its register, and two reads did not count: through a truncation, and by
  the arithmetic a load folds into (`compile::late_reads`). `heat_grid` +14% to 0, `big_multiply` +14% to +3%.
- A value only later blocks read was computed before the block's call and kept in memory across it. It goes after
  the call, unless that keeps more values alive than it frees. `clamp` +7% to 0, `queens` +2% to 0.
- A constant only the end of the block needs is made at the end. `global_random` -3%.

**`funnel_mix` is the position effect**: another order of its new loop takes x0.898, which is all it lost.

**Critical paths in real latencies: nothing.** With 3 for a multiply or `shld`, 4 for a load or a float operation,
and 1 for the rest, in place of 1 for all, the geomean is +0.02% and `early_exit` loses 3.5%. A table of latencies
would not make this scheduler better.

## A byte out of a wider value, in 16-bit lanes: `blend_pixels` 7 times faster

`out[i] = (a[i] * w + b[i] * (256 - w)) >> 8` is `int` arithmetic in C, and clang does it in 32-bit lanes. Only bits 8
to 15 of the sum are stored, and they depend on nothing above them, so 16-bit lanes hold all that matters
(`compile::vectorize::widen`).

```text
cycles, blend_pixels:   scalar 19.7M   16-bit lanes 3.1M   by hand 3.0M   gcc -O2 19.6M   gcc -O3 3.3M   clang -O2 14.8M
```

SSE2 packs only with saturation, unsigned to bytes and signed to 16 bits. So the bits wanted are moved to the top of the
wide lane and shifted down again, filling with zeros or with the sign, and every lane fits before it is packed.

## Ordering a block from its end: 24% fewer spills and 2.5% fewer cycles

`compile::list_schedule` places a block's last instruction first, with loads, stores and calls as nodes. It replaced
a forward list scheduler and the groups between effectful ops that corrected it. Over the 40 kernels, and the programs
whose size changed:

```text
cycles -2.5% geomean   spills -24%   reloads -19%   wasted instructions -21%   instructions -1.0%   copies +0.6%
branchy_filter -33%   matmul_rt -17%   matmul_arg -12%   byte_copy -8%   hash_mix -6%   state_machine +2.7%
```

**A register's cost has to be counted for a whole expression.** Counted per instruction, a mask made of two halves of
one loaded value seems to hold two registers, so it is computed early and waits: `branchy_filter` and `transpose`
lost 11% to 12%. A constant holds nothing, since it is made where it is read.

**Among equals, what the next access waits for goes first.** Going backwards, an unrolled loop's running sum leads
down to the copy before, whose loads cannot be placed until every sum of this copy is. Followed there, all sixteen loads
of `accum_pair` ended up on top of the loop with their results on the stack (50 accesses against 10, +6%).

**A plain compare is flags too.** Only the flags half of a pair was kept next to its reader at first, so `crc_bits` made
every compare twice: +14% on some runs and 0 on others, of the same binary.

**Tried and dropped.** The forward scheduler's order as the input, in place of linearization's: 0.2% worse. A load
as soon as it frees a register: `big_multiply` +27%, `edit_distance` +6%. Breaking ties by the registers held or by the
value needed last: no difference in spills. A loop's step as early as its readers allow, or after the loads: each good for
one kernel and bad for another.

## Better forms and better orders, searched: 2% together

`tests/explore_forms.py` forces every form the e-graph holds and extraction
passed over, one class at a time and up to four together, and compiles each
promising one under 24 random perturbations of the scheduler's priorities. It is
the most a perfect cost model and a perfect scheduler could gain, less whatever 24
orders miss. Over the 24 `live` kernels, cycles against the default:

```
                             order   forms   both
as the search found them     -1.6%   -1.4%   -2.7%
re-timed on fresh runs       -1.0%   -1.0%   -2.2%
re-timed at 4 placements     -1.0%   -0.9%   -2.0%
```

The search's own number is the minimum of many tries, so only the re-timed rows
count. The cutoff for building a latency model and a joint form-and-order choice
was 3%, so neither was built. What survives is in five kernels, 4 placements:

```
call_in_pressure  -9.4%   x * 7 as shl; sub (2 cycles) for imul (3), on the longest chain
mixed_width       -8.3%   order alone
call_inlinable    -7.9%   order alone
hash_mix          -7.5%   mov ecx,1; and ecx,r10d for mov ecx,r10d; and ecx,1, and order
pointer_chase     -3.9%   a table address computed once for one folded into each load
```

Every other kernel is within 2.1%. The order effect has no explanation.
`call_inlinable`'s is one swap of `inc` and `add` at the loop's end, and
`llvm-mca -mcpu=znver3` gives both versions 4.51 cycles an iteration where 3.79 and
3.56 are measured, so a scheduler built on those tables would not find it.


## A multiply on the slow chain, shortened after allocation

`x * 7` is `imul` (3 cycles) or `mov; shl; sub` (2 cycles, two more instructions). The
e-graph holds both and never took the second, because extraction adds up children's costs
and `(x << 3) - x` pays for `x` twice.

**Counting a shared operand once in extraction** fixes that and is not kept. On scalar values
it gave `call_in_pressure` -12.7% and nothing slower among the kernels. On vector values
too, `array_stride` lost 12.6% and `call_inlinable` 13.4%, for the reassociated sums it
prefers. Loops of nine independent products lost up to 53%: `shl` does not free its operand,
so the scheduler runs every product's first half before any second half, and the registers
run out.

**What is kept** leaves `imul` alone until registers are assigned (`emit/const_mul.rs`).
3, 5 and 9 become one `lea` everywhere. The two-instruction forms are taken in an innermost
loop whose rounds are chained for longer than its arithmetic needs on four ALUs
(`compile/latency.rs`). Without that test, loops of seven and nine products lost 21% to 25%.

```
                                   cycles
call_in_pressure                   -7.9%
tail_recursion                     -1.1%   the other 22 kernels keep their code
one chain,  x 7, 17, 31, 33        -20%
2, 3, 4, 5 chained products x 7    -20%, -16%, -4%, -21%
6, 7, 9 chained products           within 3%
x 3, nine products                 -13%
```

`call_in_pressure` gains 5% less here than in extraction, which also changes what is spilled.


## A loop index proved non-negative, and a price near zero

`Sext(x)` is `Zext(x)` when known bits cover the sign, and `mov r32, r32` is
eliminated at rename where `movsxd` occupies an ALU. Known bits alone never prove
it for a loop index, since `i + 1` may carry, so the fact comes from the exit
test: a parameter that enters `>= 0`, steps up and is tested `i < n` stays in
range (`indvar::record_counter_ranges`, `BLITZ_PASSES=-index-range`).

```
movsxd over the 24 live kernels   80 -> 32
cycles                            geomean -1.55%  branchy_filter -10.5%
                                  bitscan -5.4%  histogram -4.8%
```

Pricing that zero extension as free, latency 0 and size 1, regressed 234 rows
across all four corpora and improved none. **A node priced near zero is an
attractor**: every class holding one looks cheap, and extraction routes subtrees
through it. It is priced at its honest two bytes.


## The previous round's value added last: 31% on `nested_carried`, 35% on a vector sum

`p' = ((p + a) + b) & m` makes the next round wait for two additions and a mask. `p' = ((a + b) + p) & m` has the same
operations and one addition less on the chain. `clang` orders its sums this way and `gcc` does not.
Patched into `nested_carried`'s binary first, then done by `compile::reassociate`:

```
nested_carried, whole program                    cycles
  as it was                                      26.7M
  the two additions swapped                      18.5M   -31%
  the carried value left unmasked instead        19.8M
  both                                           18.1M
  clang, which also does three rounds at a time  15.0M

compare_perf        nested_carried -31.4%  array_stride -5.3%, the other 5 changed kernels within 1%
1024 ints summed, four vectors a round           21.9M to 14.1M
```

The rules for this failed in the e-graph (next entry), because no cost of a node says what a loop waits for. The pass
simulates the loop's rounds instead, and reorders only a sum on the slowest chain, and only where the units leave room.
For a vector body copied four times this does what a second accumulator would, with no extra register across the loop.

Three traps on the way. The copies of an unrolled counter are `((i + 4) + 4) + 4` until the rules run, which counts as a
chain of four unless constants on one base are taken as one step. And the sum's last `paddd` has to name the total
first: it writes over its first operand, and the other way round leaves a copy in the loop. Naming every new term first, and
not only the total, computed sixteen terms before adding any: 14 spills, and 9% slower where the right order is 8% faster.

Not done: unrolling a scalar loop, which is what is left between 18.5M and 15.0M (see the notes' decisions).


## Distribution and reassociation rules

**Exploration-shaped rules do not pay here, and the experiment has a number.**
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


## A register-pressure check on the inliner

**A register-pressure check on the inliner is measured out, after four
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


## Iterated coalescing

**Iterated coalescing is worthless here.** George & Appel's leverage is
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


## Saturating the e-graph

**Equality saturation converged in two rounds and was worth 0.39%**, which is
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


## Whole-function tables rebuilt per loop

Compiling got 23% cheaper with the output byte-identical, and most of it was one mistake
made in many places: something as wide as the function worked out again for every loop.

| | Before | After |
|---|---|---|
| `big.c`, 6048 lines, instructions | 2,505M | 1,919M |
| `big.c`, wall time | 273ms | 217ms |
| One function of 800 loops, wall time | 7.46s | 0.91s |

What each step was worth on `big.c`, in instructions:

- **Branch relaxation and loop alignment, -4.8%.** Instruction sizes are computed once
  instead of every round, short branches are a `Vec<bool>` instead of a tree, and a loop is
  padded by looking at the branches near it instead of all of them.
- **The e-graph's table keeps its capacity through a rebuild, -1.9%.**
- **SCCP rebuilds once, -1.4%.** Dropping block parameters refiles every node anyway.
- **A block's edges held inline, -11.7%.** Nine passes detect loops, and each allocated a
  `Vec` per block for at most two edges.
- **The rest, -5.8%, and nearly all of the 800-loop gain.** Loops are found with a numbered
  dominator tree instead of a walk up it; the vectorizer looks for loops again only when one
  is around the loop it changed; strength reduction rebuilds the e-graph once per function;
  liveness visits blocks in post-order, because the blocks vectorization appends are
  numbered out of order and a value went back one loop a round; and linearization leaves
  flags out of its scope map, where every block took out and put back one for each earlier
  loop.

A function's compile time was a poor guide to any of this: `big.c` has many functions of
ordinary size, where a quadratic pass costs little. Doubling the loops in one function shows
it at once, and needs no baseline. At 100 to 200 loops the ratio is `x2.18`, and `x2.35`
with the vectorizer's old per-loop predecessor list put back, so the gate's limit is `x2.3`.
At 200 to 400 the allocator's own growth hides the difference.

## `-O0` compile time against `-O1`

**`-O0` is not slower than `-O1`, and the reason it used to be is settled.**
Compile time is `~(B*C)^0.86` with both levels on one curve, so `-O1` was
never intrinsically cheaper -- it handed the same pipeline a smaller IR. DCE
was the whole of it: on a 6048-line input it deletes 2519 of 3763 blocks and
zero dead loads. The CFG half of DCE now runs at every level and the dead-load
half stays on `-O1`. Do not re-open this as a profiling question.


## What longer live ranges cost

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
was.** `compile/split/` is already the spill-before-colour pass Braun-Hack (CC 2009,
*Register Spilling and Live-Range Splitting for SSA-Form Programs*) describes:
pressure-driven, run ahead of allocation, and gated on a real colouring probe
(`spill_rounds` of 0). `allocate_global`'s colour-then-spill loop is the
*fallback* for what the splitter could not relieve, not the primary path. So the
Braun-Hack import that looked available here is the eviction **rule**, not the
ordering -- and the Belady entry in `docs/MEASURED.md` is what happened when
that rule was tried.

A probe that does not fit still chooses spills and writes a failure message nobody
reads. Returning before both moved compile time by -1.3% on `big.c` and -0.4% on a
large generated `args` program, inside the noise of each. Not kept.


## Four pointers that step alike are one pointer: 14% on `heat_grid`

`heat_grid` was `x1.17` of clang with the same vector arithmetic. Its loop reads three rows and writes a fourth, and
`lsr` gave each its own pointer: four `lea`s and a copy a round, where clang indexes all four with one register. The
loop was edited by hand, one difference at a time:

```
blitz as it was                              14.79M
one index in place of four pointers          12.59M  -14.9%
two vectors a round, on one index            12.42M  -16.0%
two vectors, the load they share done once   11.49M  -22.3%
one vector, that load carried to the next    12.14M  -17.9%
no overlap checks before each row            14.34M   -3.1%
clang -O2                                    12.11M  -18.1%
```

Now the first pointer is carried and the others are it plus a distance computed on entry (`lsr::reduce_groups`), which
the addressing mode adds. That takes the registers the pointers took. `from[at + 1]` is the pointer's own next value,
and reading it from a register needed the old and the new pointer at once, so a copy a round. It is folded into the load
now (`linearize::own_steps`), worth 3 of the 14 points. `heat_grid` is `x1.02` of clang; `clamp`, `byte_copy` and
`transpose` changed within noise. Each array past the first costs a `sub` before the loop: +0.23% instructions over
the 14 rows of the codesize table that changed.

Sharing the load is the next section.


## Reading and writing decimal numbers: 5% on `read_numbers`, and a copy worth keeping

`read_numbers` parses decimal text and writes it back, and was `x1.18` of gcc. Its assembly edited by hand:

```
blitz as it was                                        7.91M
reader: test at the bottom of the space loop           -3.1%
reader: one range check, sharing its `x - 48`          -3.5%
reader: those, `v * 10 + d` as two `lea`, `movsx` load -8.8%
writer: `/ 10` without the sign fix, value known > 9   -3.5%
writer: a 64-bit index in the copy loop                -2.7%
writer: no copy before a byte is stored                -1.0%
all of them                                           -15.5%
gcc -O2                                                7.32M
clang -O2                                              7.10M
```

Alone, the range check and the `lea`s were worth nothing (+0.2%, +1.7%). The reader's four are built, -5.1%:

- A loop whose test loads through a register is turned, so it has one branch a round (`compile::rotate`). It also gave
  `early_exit` 4%.
- `x >= 48 && x <= 57` is one unsigned compare of `x - 48` (`compile::range_check`).
- `movzx r, [m]; movsx d, r` is one load (`emit::mem_fold`). A 32-bit load keeps its `mov`, which gets a stored value
  sooner.
- `v * 10 + d` missed its `lea` where the shift was the right operand of the sum, which class numbering decided.

The writer's division is built, -4.8% more, and -3.0% on `sort_search`: below a branch that proves a value not negative
it is divided and widened unsigned (`compile::branch_facts`). The proof has to reach the multiplier. As a plain unsigned
division `v / 10` needs a multiplier over 32 bits, which no immediate holds, and the kernel lost 3.8%. Knowing that
`v < 2^31`, the multiplier fits.

**A copy that costs nothing when removed, and 2 cycles a round.** A truncation is lowered as `mov`. Letting it take the
register of the value it narrows removed 4% of all copies and gave `read_numbers` another 0.5%, and `struct_fields`
lost 13%: its fill loop went from 4.02 cycles a round to 5.99 with one `mov` less and nothing else changed. In a copy of
that loop:

```
as it was, with the `mov`                              4.02
without it                                             5.99
a `nop` in its place, or one or two at the top         5.99
three `nop`s at the top                                4.02
the counter's `inc` moved up to after its last read    4.02
`x * 11` as two `lea`s for `imul`                      4.39, or 4.03 with the `inc` moved
```

It is the position effect again. The change is not kept while the scheduler cannot see units; the patch and the loop are in
`~/.cache/blitz-perf/unit-position/trunc/`. Merging the two values into one VReg was also wrong: a VReg has one type and
lowering takes the width from it, so `rol ebx, 7` became `rol rbx, 7`. They may share a register, as a colouring hint
gives them, and never a name.

**`x * 11`, `x * 13`, `x * 25` as two `lea`s** take 2 cycles for `imul`'s 3. In a loop chained through such products
that is 25%, and level with gcc. Everywhere, it gave `struct_fields` 9% and cost `blend_pixels` 10% and `clamp` 3%, so the
rule for the other two-instruction forms stands: only where the chain is what a round waits for. `x * 7` stays
`mov; shl; sub`: as two `lea`s `call_in_pressure` lost 15%.

## `transpose`'s column walk against clang: the jump is the gap

`b[j * 32 + i] += a[i * 32 + j]` is most of `transpose`, `x1.18` of clang and `x0.96` of gcc. The walk on its own, in cycles
an element:

```
blitz: load, add to memory, two steps, compare, jump   1.33
the steps as `add`, or moved ahead of the store        1.32 to 1.33
one counter with a scaled index                        1.29
load, add, store as three instructions                 1.49
two elements a round, which is clang's loop            1.07
four elements a round                                  1.08
```

No form of one element a round comes near two. What two save is a jump and two steps an element, and four save nothing more.
Unrolling a scalar loop makes code larger, so it waits for a decision.

## An index costs no instruction: 15% on `histogram`, 7% on three others

`histogram` was `x1.14` of clang, whose loop does two elements a round. Ours did `b = (v >> 3) & 63; if (b > 40) b -= 40;
hist[b]++` with two instructions more than needed. By hand, in cycles an element:

```
blitz as it was: `mov ecx, edx` for the counter, `movsxd` for b   2.60
without the counter's copy                                       2.60
`mov eax, eax` or `mov ecx, eax` in place of `movsxd`            2.60
without either                                                   2.15
clang's loop, two elements a round                               2.30
```

Three things were missing, none of them about this loop:

- **What a value can be after two ways meet** (`compile::ranges`). `b - 40` is in 1..=23 where `b > 40`, and `b` in 0..=40
  on the other way, so the sign extension is a zero extension. The answer holds at a block and is not written into the
  e-graph: if a rule later finds the merged value equal to one computed above the branch, its bound would be wrong there.
- **Which registers have a clear upper half, over every way into a block** (`emit::dead_inst`). It was known along
  fallthroughs only, and nothing was known at the top of a loop.
- **A copy that only addresses read** (`emit::copies`). An index is widened before it is scaled. With the upper
  half clear that is a copy, and the address can read the register copied.

Over the 40 kernels, against the commit before:

```
histogram -15.0%   array_stride -7.2%   sieve -7.0%   hash_mix -6.6%   sort_search -4.7%   read_numbers -4.6%
hash_table -3.8%   clamp -2.4%   transpose -2.1%
big_multiply +16.9%   funnel_mix +7.7%   pointer_chase +4.4%   mixed_width +3.7%   geomean -0.6%
-O1 code that changed: copies -9.0%, instructions -1.8%
```

**The four losses are one `mov` fewer** and nothing else. `big_multiply`'s loop, in cycles a round:

```
with the counter's copy                          2.76
without it                                       3.20
without it, a `nop` at the top                   2.75
without it, `inc` right after its last read      2.83
without it, `inc` last                           2.85
```

`funnel_mix` takes 6.8 with the copy, 7.3 with `inc` right after its last read and 8.1 to 8.4 with it in any of twelve later
places. **Moving every counter's step there** was tried over all 40 kernels as a pass on finished code: `big_multiply` -9.0%,
`mixed_width` -6.8%, `state_machine` -2.3%, `hash_mix` +6.9%, geomean -0.3%. Not kept. It is the third rule of its kind that
helps some loops and hurts others, and a machine model is what could tell them apart.

## Six operations a round remember how the loop was entered: 1.12 or 1.33 cycles

`transpose`'s walk down a column is `mov; add [m]; lea; lea; cmp; jb`. Two builds with the same six instructions on the
same byte boundary ran it at 1.12 and at 1.33 cycles an element, on every run. They differed in the order of the five
instructions that set the loop up. Patched in place, with the bytes before the loop split into more or fewer `nop`s:

```
                         1 nop   2 nops   3 nops   4 nops   5 nops     millions of cycles, whole kernel
limit computed first      36.6     36.5     33.9     33.8     33.8
limit computed last       33.8     33.8     33.9     36.8     36.8
```

Other registers in the loop changed nothing. The processor dispatches six operations at a time, so a loop of six keeps
for all its rounds whatever split it was entered with, and `add [m], r` and the two `lea`s land in other places of a group.
Loops of any other size drift through every split. This is `blend_pixels`' position effect with the position set from
outside the loop.

A kernel of this shape can move by 8% with any change to the code around it. `transpose` did, by +12.7%, +7.8%, +8.0% and
-0.6% in four builds whose hot loops were the same. **Read the hot loop before believing its number.**

A probe that pinned the program to one core and did not watch the core's second hardware thread showed 33M to 46M for one binary and
suggested the stack's position. `tests/cycles.py`, which does watch it, gave 33.2M at all of them.

## An address the counter indexes: 4% on `big_multiply`, and what `inc` before `shr` costs

`big_multiply`'s loop is `t = digit * b[j] + out[i + j] + carry`. `out + i * 4` does not change in it and `j` stays alive for
`b[j]`, so a pointer stepped for `out[i + j]` was an instruction a round for nothing. `lsr::index_by_counter` computes the fixed
part on entry and lets the addressing mode add the counter. By hand, cycles a round:

```
pointer stepped beside the counter                    3.12, or 3.35 with the loop moved by 16 bytes
one index, `shr` then `inc`                           2.67 to 2.79
one index, `inc` then `shr`, as the scheduler has it  3.01 to 3.06
```

`lea` or `add` for the sums, and the copy of the sum before its low half is stored, make no difference (2.70 to 2.79).

Kernels: `big_multiply` -4.1%, `array_stride` -2.9%, geomean -0.15%. What is left on `big_multiply` against gcc (x1.15) is that one
swap, the position effect. The same rule for a counter whose start is known only at run time costs a shift and a subtraction
per address, which the remainder loop after a vectorized one does not earn back: `heat_grid` +3.3%.

## A stack slot's alignment was not kept

Each slot of a frame has an alignment and nothing read it: slots started wherever the spills before them ended. One spill
more moved two arrays of `transpose` to 8 past a multiple of 16, and 16-byte accesses that cross a cache line went from 119
to 880,000. Slots of 16 bytes or more now start at a multiple of 16, as the System V ABI says of arrays (section 3.1.2), and
wide ones are placed first so that one word at most stays empty. An alignment over 16 is refused, since RSP has no more.
`heat_grid` +2.1% for it: its loop starts at element 1, which the old layout happened to put on a multiple of 16.

## Integers to floats takes both halves of the vector

`xs[i] = (double)((i + seed) & 63)` filled at 2.95 cycles an element. Said over two 64-bit lanes it needs only the low
two of four integer lanes: 1.58. Four integer lanes and two conversions, the second of `pshufd 0xee`: 1.06. So the loop
runs in 32-bit lanes and a `double` is a pair of vectors (`vectorize/halves.rs`). `float_reduce` 60.2M to 53.8M cycles,
gcc 53.3M. What is left there is the sums, which keep their order and wait on one addition each.

`double* out, int* in` also step differently, so no distance between them says whether they meet. The range check nests
already had answers it (`vectorize/ranges.rs`). `out[i] = (double)in[i] * 0.5`, cycles a call:

| elements | 1 | 2 | 3 | 4 | 5 | 8 | 16 | 64 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| scalar | 5.9 | 8.1 | 9.2 | 10.3 | 11.5 | 15.9 | 28.1 | 107 | 1667 |
| vectors | 9.9 | 11.1 | 13.2 | 11.3 | 13.5 | 13.8 | 18.9 | 49 | 662 |

A test that wrote 4 bytes just before the call where the loop loads 16 read 31 cycles for 4 elements: a store that does
not cover the load after it, not the check. Unsigned integers stay scalar: whether one is below 2^31 is not known this early.

## What `sieve` still pays: an index extended every round

`for (j = i * i; j < n; j = j + i) composite[j] = 1` was `movsxd; mov al, 1; mov [m], al; add; cmp; jl`, `x1.11` of
clang. By hand over the whole kernel, millions of cycles:

| the store loop | cycles |
|---|---|
| as it was | 13.21 |
| the constant in the store | 12.43 |
| no `movsxd`, the constant in a register set outside | 12.95 |
| both | 11.48 |

The constant is built. The fold asked whether the register dies within its block, and round a loop only the whole
function shows that, so it moved to `emit::mem_fold`. Liveness at a `ret` now holds only the register the function
returns in (`emit::dead_inst::Exit`): `rax` counted as read even in a `void` function. A byte access no longer takes a
`rex` for its address. `read_numbers -2.5%`, `sieve -1.6%`, `blend_pixels -1.0%`, optimized code 0.6% smaller.

The `movsxd` stays. `j + i` may pass 2^31 where `n` is above 2^30, and blitz's 32-bit addition wraps. gcc and clang drop
it because C leaves signed overflow undefined, which the IR has no way to say. Whether it should is in the notes under
"Waiting for Edgar".

## 64-bit integers beside 32-bit ones: 3.8% on `hash_table`

`hash_table` was `x1.07` of clang. By hand, millions of cycles, blitz 29.48, gcc 28.15, clang 27.67:

| changed | cycles |
|---|---|
| `slot_of` without its two register copies | 29.70 |
| `slot_of` as gcc or clang writes it | 30.73, 29.85 |
| the array's address in the unused `rbp`, or remade by `lea`, not reloaded | 29.61, 29.47 |
| the generator's two constants kept over the call | 28.92 |
| `keys[i] = 0; values[i] = 0` as two loops | 29.43 |
| the same four rounds at a time | 28.32 |

The last is built: a 64-bit integer in a loop over 32-bit lanes is a pair of vectors, as a `double` was
(`vectorize/halves.rs`). It loads, stores, extends by sign or zero, adds, subtracts and combines bits. `hash_table -3.8%`,
no other kernel changes.

Keeping the constants needs the caller to know which registers `slot_of` leaves alone, as gcc does (`-fipa-ra`). It is
worth 1.9% here, under the bar, and no other kernel calls a small function it does not inline from a hot loop with
constants to keep.

## What separates the outside programs from gcc: the stack

Counted over the 18 outside programs, blitz `-O1` against `gcc -O2` 14.2: `x1.39` the instructions, `x1.59` the loads, `x1.45` the
stores. By kind, for every 1000 instructions gcc runs (mean of the 18):

| | blitz | gcc |
|---|---|---|
| loads from the stack | 150 | 40 |
| other loads | 190 | 153 |
| stores to the stack | 61 | 18 |
| other stores | 65 | 56 |
| push, pop, call, ret | 36 | 25 |

So the stack accesses are about 150 of the 390 instructions blitz runs more. Most in `lz4` (547 loads against 69), `zstd`
(318, 118), `monocypher` (297, 118), `zlib` (187, 14) and `quickjs` (174, 25). `tweetnacl` alone has fewer than gcc.
The kinds are estimates: samples of `instructions:u`, each spread over its basic block. The totals are counted. "The stack" is any
`[rsp...]`, so arrays and structs in the frame are in it with the spills. **What it costs in cycles is not known**:
`lz4` runs `x2.06` the instructions in `x1.22` the cycles. Program: `~/.cache/blitz-perf/ablate/stack_traffic.py`.

**No single optimization of gcc's explains the gap.** Six programs (bzip2, cjson, coremark, kissfft, lodepng, lz4), gcc
with one thing changed at a time, cycles in geomean: no inlining +8.6%, no jump threading +5.9% (`coremark` +37.5%), no loop header copying
+5.5%, no builtins +4.7%, no if-conversion +4.5%, no strict aliasing +3.5% (`kissfft` +12.2%), no partial redundancy elimination +0.2%, no
vectorizer -0.1%. `-fwrapv`, signed overflow defined as in blitz, +0.5%. `-funroll-loops` made it 2.1% slower. blitz has a form of
each of the large ones but strict aliasing. All 522 builds are in `~/.cache/blitz-perf/ablate`, and `time.py` there times the other 12.

## Registers left over after allocation: 2.2% over the outside programs, 7% in zlib and zstd

Of the stack loads blitz ran in the 18 outside programs, 1% were at points where every register was taken. The rest had a
register free since the slot was last touched in the block, or were the first in their block. A third of all stack accesses had one
register free for the slot's whole life or a whole loop. Causes were sorted with `causes.py` and `promote.py` in `~/.cache/blitz-perf/ablate`.

`emit::slot_registers` reads those slots from the free register. Loads from the stack for each 1000 instructions of gcc's went from
150 to 90 (gcc 40), stores from 61 to 55 (gcc 18). Cycles: zlib -7.0%, zstd -6.6%, miniz -5.5%, bzip2 -5.2%, monocypher -3.8%, lz4 -2.6%,
lodepng -2.5%, stb_image -2.4%, kissfft -2.0%, the other nine between -1.3% and +0.6%. Over the 18, `x1.251` of gcc to `x1.223`. The 40
kernels: -0.6%, `call_in_pressure` -15.9%. In the code size rows that changed, 47% fewer reloads, 22% more copies, 1.2% more
instructions and 1% fewer bytes. Compile time in instructions: +1% on `big.c`, +3% on quickjs, +5% on sqlite.

**The copies it leaves are nearly free.** Pointing every reader past them (`emit::copies` with `Reach::Everywhere`) takes out 3% of the
instructions and 0.3% of the cycles over the 18 (`x1.220`): lodepng -1.9%, quickjs -1.6%, wren +1.2%, sqlite +1.1%. Left out.

**Timed beside a renderer, zstd showed -13.8% and -5.4% for one binary.** Its data does not fit the caches a neighbour uses. The counts
of loads repeat to 0.1% on any machine, so they say whether a change like this works before the cycles do.

## An interpreter's dispatch had every register free: quickjs -4%

At the dispatch of quickjs's interpreter loop, which 236 ways lead to, blitz had no value in a register and all 14 free. `sp`, `pc` and
the opcode crossed it in the stack. `emit::slot_registers` took a register only where every way in held the slot, and 116 of the 236 did
for `sp`. Now the ways that lack it load it, where a third of the weight coming in has it.

quickjs, best of 4 in millions of cycles, with the code moved by 0, 16, 32, 48 and 80 bytes:

| | | | | | |
|---|---|---|---|---|---|
| before | 2821 | 2755 | 2743 | 2729 | 2759 |
| after | 2677 | 2664 | 2650 | 2656 | 2674 |

It is `x1.24` of gcc from `x1.30`, with 7% fewer loads. Loads fell in all ten programs counted, by 0.4% to 4%
elsewhere, and cycles over the other 17 did not move (`x1.083` both). Compile time in instructions: +1.3% on quickjs, +1.9% on sqlite.

**wren reads 3% to 5% slower and is not.** Moved by the same five steps it took 8620, 10042, 8528, 9160 and 8963 before, and 8425, 8407,
8357, 8374 and 8425 after. The old build varies by 18% with its address, and the unmoved one is a lucky place.

**Fetching is not what quickjs waits for.** gcc 2103M cycles and 8981M instructions, blitz 2796M and 12984M: slots lost to fetching are
97M cycles of the gap. The number of instructions is not the whole of the rest either: see the next section. A first reading said four times that. Its core was shared with
a renderer: cycles and slots lost to fetching are worth nothing unless the machine is quiet.

`__builtin_expect` now marks blocks as rare, which go behind the rest of the function and count for an eighth in the weights above. On its own
the order gave quickjs -1.0%, yyjson -0.5%, lz4 and zstd nothing.

## A field reached from its struct in every block, and a `movzx` on a chain: 1.1% on 18 programs

An address that several blocks used was computed once above them all and kept in a register: `lea r9,[r12+0x24]`, then `[r9]` in each. Every field of a struct took a register so, and spilled
others. An address that is a register or the frame plus a constant is now encoded in every access (`linearize::field_addresses`). The base takes no more registers than the address
did. One with an index still folds only in the block that computes it.

16 of the 18 programs run fewer instructions: `lz4` 3.7%, `sqlite` 3.1%, `minimp3` 3.0%, `zlib` 2.5%, `zstd` 2.4%. Our own kernels compile to the same code but for six, which are level or
faster. O1 spills over the test programs that changed: -16%.

**`miniz` got 2.5% slower by it, at each of seven addresses**, with fewer instructions. Its hot loop walks a chain of 16-bit links: `movzx rax,WORD PTR [r12+rcx*2]`, then `movzx rdi,ax`. The
second clears bits that are clear. It is an operation of one cycle, on the one chain the loop waits for. It was dropped only where both registers happened to be the same, and the new allocation gave
two different ones twice more. A `mov` of 32 bits between registers is done while renaming and takes no time, so such an extension is now a `mov` where it cannot go
(`emit::copies`): `miniz` -3.6%, with the same number of instructions.

| cycles of gcc's | before | after |
|---|---|---|
| `sqlite` | 1.150 | 1.109 |
| `bzip2` | 1.065 | 1.030 |
| `zstd` | 1.147 | 1.113 |
| `wren` | 1.127 | 1.099 |
| `cjson` | 1.092 | 1.066 |
| `zlib` | 1.092 | 1.068 |
| `qbe` | 1.111 | 1.091 |
| `stb_image` | 1.195 | 1.171 |
| all 18 | 1.087 | 1.075 |

`quickjs` read 5.7% slower in that run. Over seven addresses it is between 5.7% faster and 6.9% slower, 0.9% slower on average, so it is not known to change. Compiling takes 2.3% more
instructions on `sqlite` and 0.9% on `quickjs`, spread over all passes.

## The word `inline`: 4% on `lodepng`, 1% on three others

tinyc dropped the word. gcc lets a function that has it be 70 of its units large at `-O2` and any other 15, and libraries put it on what they call in their hot loops: `ZSTD_count` was
called from 496 places. `Inlining::Hinted` multiplies the inliner's limits. Instructions run, and cycles (4 runs):

| factor | `qbe` | `wren` | `lodepng` | `zstd` |
|---|---|---|---|---|
| 2 | -3.1% | -1.7% | -1.2% | 0 |
| 5 | -3.1% | -1.7% | -1.2% | -2.3% |
| 20 | -3.1% | -1.7% | -1.2% | -2.3% |
| cycles at 5 | -1.0% | -1.1% | -3.6% | -1.4% |

It is 5, near gcc's 4.7. Code grows by 21% in `zstd`, 1.2% in `quickjs`, and at most 0.3% in the others. `quickjs` changes by less than its addresses do. The other 13 programs compile to the same code.

## A value that ways into a join leave in a slot: worth nothing

`ZSTD_newRep` copies three `int`s as 8 and 4 bytes, writes them again one by one on some ways, and copies them out as 8 and 4. A load that takes bytes of two stores waits until both
are in the cache, and 7.6% of `zstd`'s samples were on that load, 3.2% in gcc's code. `compile::forward` keeps what a slot holds only where all ways into a join agree. With
a parameter for what they do not agree on, the load is gone and so are the samples, and the program takes as long as before: 846M cycles and 846M, best of 12.

The load was waiting for `opt[prev]` anyway. **Samples say where the processor waits to retire, not what it would save.** Only the program with the thing taken out says that.

Over the seven programs whose times could change: -0.5% to +0.1%, for 1.3% more compile time on `sqlite`. Out. The patch is in `~/.cache/blitz-perf/slot-params`.

## No queue is fuller than gcc's: extra instructions go with the gap, and no kind of them explains it

The 18 outside programs, blitz beside gcc, with the counters of the dispatcher. Programs in `~/.cache/blitz-perf/slots` and `ablate`.

**The queues in front of the units are not it.** Together they are full for less time in blitz's code than in gcc's in most programs where blitz is slower, quickjs most of all.
minimp3 and kissfft wait for vector registers, and gcc's code waits longer. `fe_mul` was the one case of its kind.

**The gap has the size of the extra instructions.** blitz runs 1.27 times gcc's operations. Extra cycles against a sixth of the extra operations, the most
that go in per cycle, over the 18: slope 0.99, correlation 0.78, and 2.6% ahead of gcc where there are none.

| | extra Mcycles | extra operations / 6 |
|---|---|---|
| quickjs | 825 | 899 |
| wren | 887 | 734 |
| sqlite | 289 | 241 |
| zstd | 122 | 123 |
| qbe | 61 | 54 |

**It is not a price per instruction.** Taking 3% of them out as copies gave 0.3%, and 3% of quickjs's as spill stores gave nothing. By kind, for 1000 of gcc's: copies +63, spill loads and
stores +63, `cmp` and `test` +47, sums and shifts +30, other loads and stores +42, extensions +21, constants +15, calls, `push` and `pop` +10. Which kind goes with lost cycles cannot be told from
18 programs: the best, calls with their pushes and sums with shifts, correlate at 0.5.

Two kinds were priced and are out:

- **`cmp r, [m]`.** blitz never makes one and gcc runs 28 in 1000 instructions. It saves no operation on Zen 4: a `cmp` of two registers is one with its jump, and a `cmp` with memory
  and its jump are two, as many as the `mov` and the pair. With an immediate, an index and a displacement they are three. It is a matter of size.
- **Saving registers only on the ways that need them** (shrink wrapping). gcc without it, over the six programs where blitz pushes most: +0.3% cycles, wren the most with +1.0%.

## Multiplications that wait keep everything else out: monocypher -7.5%

`fe_mul` multiplies two numbers of ten digits: 110 multiplications, then twelve carries. It took 161 cycles a call to gcc's 141. Cycles a call,
independent ones, with one thing changed at a time in the assembly, and what a model of three rules gives:

```text
             blitz   x*19 by lea   33 fewer copies   both    in the order given   gcc   clang
measured     161.3   164.1         159.1             159.5   140.2                140.9 142.9
model        161     160           160               157     142                  139   145
```

The model: five instructions go in per cycle, one multiplication starts per cycle, and with six waiting for the multiplier **nothing goes in**. The two
numbers were picked from 72 combinations to fit these seven. The counters agree on the last rule: the scheduler queue that the multiplier takes from is
full for 31 to 35 cycles a call, in gcc's code too, and no other is.

So copies between the products are free, since the products take 110 cycles anyway. Instructions with no product near them are not. `compile::list_schedule` puts a sum
off while it would start holding its inputs, which put all the carries behind all the products: 150 instructions during which the multiplier did nothing. The block as it
came in has the carries between the products, and stores each digit as soon as it is done.

`list_schedule::through` counts an order by the three rules. Where multiplications pile up, the order given is counted too and taken if it is 5% shorter. `fe_mul`: 133
cycles a call in a chain and 141 independent, from 160 and 161, where gcc has 147 and 141. monocypher `x1.158` to `x1.071`. In the 18 outside programs only `fe_mul` and `fe_sq` change.

**The order given everywhere is worse**: +2.1% over the 18 (kissfft +11.6%, zstd +8.6%, bzip2 +4.5%). **By registers it cannot be chosen**: added up over the block, the slow order
is short of fewer (5053 to 5849), and both read and write the stack 180 times.

## The bits of a float went through memory: wren -1%, quickjs nothing

A union written as an integer and read as a double was a store and a load, in 321 places of quickjs and 166 of wren, where gcc has 15 and
2. Store forwarding took only integers. It takes the bits of floats now, and a `movq` moves them. 4 and 0 are left.

wren: 8528M to 8431M cycles, the mean over five addresses, builds taking turns. quickjs: 2660M to 2671M, the median over 13 addresses in 64 KB, which is
level. qbe, sqlite and yyjson within 0.4%, and the other 13 have the same code.

**A negative float constant was a subtraction.** `-2.5` is built as `-0.0 - 2.5`, which nothing folded. It is a constant now. In the 113
programs of the size check that changed at `-O1`, 5% fewer instructions and 24% fewer spills, most of them generated. In the outside programs seven
changed, none by more than the noise.

**quickjs has unlucky addresses that cost 8%.** At 2 of those 13 addresses, and at all five of the first test, the same instructions took 2.85 to 2.90G
cycles: 7.9M jumps were mispredicted, not 2.4M, about 42 cycles each. Of the indirect ones 3.7M and not 0.7M. The build before had none in 13. The misses are
spread over dozens of targets, so no one jump is to blame. Shifts of 16 to 80 bytes did not leave the bad place, so a test of positions
has to go further: 64 KB in steps of 64 bytes.

**By opcode**, with line information in both builds, `JS_CallInternal` holds 60% of the gap to gcc and no opcode more than a tenth of
that. The five arithmetic ones (`mul`, `add`, `div`, `sub`, `mod`) are 29% of it together. The code before the first opcode seems to be a
fifth, but most of that is the dispatch all opcodes share, which gcc copies into each.

## A spill store costs nothing: 20% fewer stores in quickjs, no cycles

quickjs's loop writes `sp`, `pc` and the opcode to the stack at each dispatch, and mostly slow ways read them. A pass on the final code
let each store wait while a register held its value, and made it only on the ways that read the slot. It was right (every gate but
two style warnings) and is not kept. quickjs lost 20% of its stores and 3% of its instructions. Best of 4, at five addresses, twice, in
millions of cycles: 2621 to 2691 before, 2646 to 2735 after. By slot: the opcode's alone nothing, `pc`'s alone nothing, both 1%.

lz4 lost 7% of its stores and 0.1% of its cycles, wren 4% and 0.8% at all five addresses. The other 15 programs were within 1.4% either
way, and the 18 `x1.094` before and after. Compile time in instructions: +1.5% on quickjs and sqlite.

**The price by hand misled.** Without the variable in the C, quickjs took 3% fewer cycles at four addresses. That edit also
changed what else was spilled, so it priced more than the stores.

So neither copies nor stores are what quickjs pays for. Both go away by the hundred million and leave the cycles where they are. The
patch and the edited C are in `~/.cache/blitz-perf/store-sink`.

## Pieces of a stored value: 2.8% over the outside programs, 27% in qbe

`qbe` passes a struct of 4 bytes with two bit fields by value. It was stored whole, 8 bytes, and read back 4 or 1 at a time, and
forwarding asked for a load as wide as the store. That kept each copy in memory: 30% of what `qbe` ran. A narrower load is now a
shift and a truncation of the stored value, a narrower store replaces a part of it, and a slot whose address never leaves the function
is known through calls and loses the stores that nothing reads (`compile::forward`, `dse::drop_unread_locals`).

Cycles: qbe -27.4%, kissfft -10.2%, lz4 -3.5%, zstd -2.7%, quickjs -1.9%, the other thirteen between -0.9% and +0.4%. Over the 18, -2.8%, and
`x1.184` of gcc. Loads from the stack for each 1000 instructions of gcc's went from 90 to 78, stores from 55 to 36. Of the 40 kernels
none changed. Compile time in instructions: +2% on sqlite and quickjs, -9% on qbe's parser.

`qbe` lost 12.4% of its instructions and 27.4% of its cycles. The likely reason, not checked, is that a byte stored into a wider value and then
read back with it cannot be forwarded by the processor and waits until the store has reached the cache.

## What the extra instructions are, and why the stack is not the rest of it

**In `lz4` the spills cost nothing.** It has the most stack loads left, 302 for every 1000 instructions of gcc's against 70. Its search
loop stores and reloads three registers each round for the sake of a branch that is rarely taken. The usual way round was patched into the binary
by hand, in the three hot copies of the loop (best of 7, with a renderer on the machine):

| lz4 | M cycles | M instructions |
|---|---|---|
| blitz | 2712 | 8001 |
| no spills on the usual way | 2721 | 7653 |
| and no tests of a `matchLength` known to be 0 | 2654 | 6545 |
| gcc -O2 | 2399 | 3951 |

A second run had the first and third row equal. In both compilers' code well over half of the cycles are at one load, of a table that is not in
the cache, and the mispredicted branches are the same (22M). Nothing the splitter does there can matter much.

**The stack is not most of what is left.** Taking 60 stack loads out of every 1000 instructions was worth 2.2% over the 18 programs, and
about 44 more than gcc's remain. What blitz runs beyond gcc, for every 1000 instructions of gcc's, mean of the 18
(`~/.cache/blitz-perf/ablate/kinds.py`, samples spread over basic blocks):

| kind | blitz | gcc | extra |
|---|---|---|---|
| copies between registers | 165 | 92 | 73 |
| `lea` | 115 | 51 | 64 |
| `cmp`, `test` without memory | 144 | 94 | 50 |
| loads from the stack | 97 | 53 | 44 |
| other loads | 218 | 185 | 33 |
| extensions | 44 | 20 | 24 |
| stores to the stack | 42 | 19 | 23 |
| constants | 32 | 15 | 17 |
| other stores | 66 | 49 | 17 |

An instruction with a memory operand counts as a load or store, so part of the `cmp` row is gcc's comparing with memory directly. The largest
row is the cheapest: pointing readers past the copies was worth 0.3%. The totals differ a little from those of `stack_traffic.py`, which counts
the operands and not the instructions.

## A float copy that waits for its destination: 5% on `minimp3`, 17% on `kissfft` with one `sincos`

**`movss xmm6, xmm10` waits for whatever wrote `xmm6` last**, since it replaces the low lane and keeps the others. So does `movsd`. The copy in front of
a two-address `addss` or `mulsd` was one of these, and tied the value to the last use of a register it has nothing to do with. `movaps` copies the whole
register, waits for nothing, and is a byte shorter. With it `minimp3` runs the same number of instructions in 5.0% fewer cycles. The two forms are gone
from `MachInst`.

**`sin(x)` and `cos(x)` are one `sincos(x)`** (`compile::sincos`), as gcc has it. In `kissfft`, which computes its table of angles anew for every
transform, the two calls took 1019M cycles and gcc's one 808M. Together with the copies, `kissfft` takes 16.6% fewer cycles: `x1.38` of gcc to
`x1.15`. How much of that is the copies was not measured. None of the other 16 programs is changed by more than noise. Over the 18, -1.2%, and `x1.172` of gcc.

What `kissfft` was thought to lack was C's rule that a store of a `float` changes no pointer, since `-fno-strict-aliasing` costs gcc 12% there. The profile
said something else.

## A helper in a cycle of calls was never inlined: 11% on `quickjs`

`JS_FreeValue` is nine instructions and stayed a call at 1826 places. Freeing a value can run a finalizer, which can run code that frees values, so it is part of
a cycle, and the inliner refused every such function. In an interpreter that is most of them. Inlining is only without end around a cycle whose functions
are all inlined, so `CallFacts` now leaves out one function of each cycle that the small ones form among themselves. What remains has no cycle, and
gives an order in which every callee is ready before its callers. Before, whatever called into a cycle came in any order.

Then the budget: `JS_CallInternal` used up its 5000 nodes, and one-line helpers further down stayed calls. A callee no larger than its call is
free now, and a function may take in as many nodes as it has.

| of gcc's cycles | `quickjs` | `sqlite` |
|---|---|---|
| before | `x1.461` | `x1.157` |
| cycles of calls opened | `x1.391` | `x1.159` |
| and the budget | `x1.295` | `x1.144` |

`cjson`, `lz4`, `qbe`, `wren`, `yyjson` and `zstd` change by -1.0% to -0.1%, the other ten not at all. The price is code: `quickjs` +14% (now 38% more than gcc's),
`sqlite` +3%, and compile time in instructions, +24.7% on `quickjs` and +5.0% on `sqlite`.

### Loads that a store blocks, and a counter that does not count them

The same profile led to `js_alloc_string_rt`: `is_wide_char : 1` stored as a byte, and then `len : 31` loaded with the four bytes around it. A load wider than
the store it needs waits until that is in the cache, here 16 of the 19 cycles of a call. tinyc took the fewest bytes for each field. A write now goes in units of the whole run
of adjacent bit-fields, which are one memory location (C17, 3.14), and dead stores are found by their bytes, which leaves one store of four: -0.9% on `quickjs`.

`ls_bad_status2.stli_other` is described as counting these loads and does not: `monocypher` has 103 for every 1000 cycles, on spills that are reloaded at
the same width. A trace of the addresses (valgrind's `lackey`) finds 0.22 for every 1000 instructions there, as in gcc's code. By the trace only `quickjs` (0.39 to 0.10)
and `yyjson` (1.56 to 0.52) had more than gcc. `lackey` shows `bts` between registers as a store and a load, which is all that `qbe`'s 1.91 is.

## One round apart, and a third of `tweetnacl` with it

`car25519` carries a big number: `o[(i+1)*(i<15)] += c-1+37*(c-1)*(i==15)`, 16 rounds. The two conditions change in the last round alone. Three forms by
hand and then the two passes (5 runs, of gcc's cycles):

| | |
|---|---|
| before | `x1.170` |
| the conditions as a branch | `x0.785` |
| the last round apart, still through memory | `x0.826` |
| the last round apart, `o[i+1]` kept in a register | `x0.689` |
| `split_rounds` alone | `x0.895` |
| `split_rounds`, and `carry` beside other stores | `x0.789` |

**The comparisons and multiplications are not what it cost.** Each round loads what the one before stored, at an address that comes out of a `cmov`
and an `imul`. gcc has the `cmov` too. The branch wins as much as the split does, since a predicted branch makes the address known at once.

`carry` found nothing in the split loop because it asked whether any other store has the load's base. It compares bytes now, in the load's round and in the
one before. The old question was also wrong for the pair's own store, which it never asked about: where the step is shorter than the store is wide,
the store of the same round overwrites part of what the load reads. No generated program had such a step. `gen_index.py` makes them now.

What the hand-made form has beyond ours is the stores: ours writes `o[i]` twice in every round.

Over the 8 of 18 programs whose code changed `x1.184` to `x1.120`: `kissfft` -5.6%, the others within 1.1%. The 18 go from `x1.135` to about `x1.107`,
worked out from those 8. Compile time in instructions: `sqlite` +0.6%, `quickjs` +0.7%.

## Loads that a loop repeats: 9% on `tweetnacl`, 2% on `coremark`

LICM moves values and left every load where it was. `M` in `tweetnacl`, 97% of its cycles, does `t[i+j] += a[i]*b[j]` and loaded `a[i]` in the inner
loop. `load_hoist` makes such a load once. Two changes were timed apart (5 runs):

| | before | `add [m], r` | and `load_hoist` |
|---|---|---|---|
| `tweetnacl` | `x1.293` | `x1.216` | `x1.166` |
| `coremark` | `x0.920` | `x0.920` | `x0.901` |
| `monocypher` | `x1.158` | `x1.174` | `x1.174` |
| `quickjs` | `x1.430` | `x1.442` | `x1.442` |

`load_hoist` lost nowhere. The other change made `mov a, [m]; lea r, [a+b]; mov [m], r` an `add` in memory, and is kept only where the address has an index.
In a loop of its own (cycles for each update):

| | load, `lea`, store | `add [m], r` |
|---|---|---|
| one place again and again | 1.02 | 1.02 |
| 16 elements in turn | 1.39 | 1.08 |

`monocypher` lost 1.4% to one such `add` in each of `fe_mul` and `fe_sq`, on a spilled sum. Patched into the old binary with no code moved it still lost 0.7%. Why is
not known: the chain above says the two forms are equal. With the limit `monocypher` is level.

Over the 18, `x1.141` to `x1.135`. Compile time in instructions: `sqlite` +1.7%, `quickjs` -0.4%.

## The inliner stopped at 100 calls: 12% on `monocypher`, 4% on `quickjs`

`blake2b_compress` in `monocypher` rotates 384 times through `rotr64(x, n)`, `(x >> n) ^ (x << (64 - n))`. Of those, 284 were calls and 100 were
two shifts and an `xor`; the function was 4202 instructions to gcc's 1532. Two causes:

- The inliner took at most 100 calls into one function, whatever their size. The limit is now on nodes added, `max_inline_nodes * 100`: 100 callees
  of the largest size as before, and more of the smaller ones.
- `funnel_shift` read `|` only. The two halves share no bit, so `^` and `+` are the same value. This holds for constant counts. With counts
  masked at run time, a count of 0 makes `x ^ x`, so `rotate_of_shifts` still takes `|` alone.

By hand in the C: `|` for `^` alone `x1.318` to `x1.288`, and with every call expanded `x1.166`. Built: `monocypher` -12.3% (`x1.158`), `quickjs` -4.4%
(`x1.491`), `sqlite` +0.3%, and the code of the other 15 is unchanged. Without the limit on calls, `explore_scaling.py` found the inliner quadratic: each call rebuilt the caller's e-graph, copied the rest of the
block and looked for the highest block and effect ids. It rebuilds once per function now and does none of the others, with the same code out. Compile time in
instructions, against the start: `monocypher` -77.1%, `quickjs` -1.9%, `sqlite` -2.4%, 400 static functions called once each -19%. Code size:
`monocypher` -11%, the other two +0.4% at most.

## A vector loop of one round is straight code: 19% on `minimp3`

`mp3d_synth`, half of `minimp3`'s cycles, adds up `float a[4], b[4]` in eight loops of four rounds. Each became a vector loop of one round
with a scalar loop of none behind it, and stayed two loops. So the arrays were stored and loaded again between the eight, and each loop asked
at run time whether they overlap what a pointer reads. Three things were missing, none of them about sound:

- The dependence test takes a slot that only the function reaches as apart from every address it cannot place
  (`AliasInfo::with_private_slots`). No check is left.
- `unroll::run_single_rounds` makes straight code of a loop of one round and removes one of none, until there is no other, and forwarding runs again.
- The unroller hands on the counter's next value as a constant. It was the sum `0 + 4`, which nothing folds before the rewrite, so the loop
  behind did not know where it starts.

`minimp3` takes 19.0% fewer cycles: `x1.390` of gcc to `x1.126`. Of the other 17 none moves by more than 1.7%. Over the 18, `x1.171` to `x1.155`. In the
code size rows that changed, 7.8% fewer instructions. Compile time in instructions: +0.7% on sqlite, +1.8% on `big.c`.

**A timing on a fixed core invented a 16% loss and a 20% gain.** Beside a renderer, `zlib` read +16.1% and `monocypher` -20.4% with the same
instructions. With a core chosen as the quietest and disturbed runs repeated, both are level. `tests/compare_outside.py` does that. The four steps
since the leftover registers, timed together by it: `x1.222`, `x1.185` (pieces of stored values), `x1.171` (`sincos` and float copies), `x1.155`.

## Loops that clear or copy as `memset` and `memmove`: worth nothing on average

Priced by gcc itself: 18 outside programs with `gcc -O2`, and with `-fno-tree-loop-distribute-patterns`, which turns the rule
off. It makes 41 copies and 5 clears into calls in lodepng, 16 clears in yyjson, and 1 to 11 in ten others. Four programs do not change.
Cycles with the rule against without: `bzip2` -3.3%, `lodepng` -2.0%, `qbe` -1.5%, `coremark` +3.4%, `tweetnacl` +15.8%, the other
nine that change within 0.5%. Over the 18, +0.7%.

The likely reason, not checked, is that most of these loops are short and a call costs more than a short loop. Reopen it for a loop whose count is known to be
large. This is gcc's rule on gcc's code, and it was not tried in blitz.

## A masked value compared with zero is one `test`: 1.5% on `sqlite`, and 7% lost on `hash_mix`

`if (x & 15)` was `mov; and; test; je`, since no rule made the flag-only form. The pair `and r, _; test r, r` was 1.9% of
`yyjson`'s instructions, 0.7% of `sqlite`'s and 0.1% to 0.4% of most others'. `X86Test` and `X86TestI` are forms of the
compare now (`egraph::isel::test_of_and`), and a mask that fits the narrower type reads the value before it was widened.

Cycles: `sqlite` -1.5%, `quickjs` -1.4%, `zlib` and `zstd` -0.8%, `cjson` -0.6%, the other 13 within 0.5%. `yyjson` runs 0.9% fewer
instructions in the same time. Over the 18, `x1.25` of gcc. In the code size rows that changed, 1.4% fewer instructions.

**Offered without looking at other uses it cost copies.** Where the masked value is wanted too, `test x, 15` beside
`and x, 15` keeps `x` alive for longer: a `mov` more in `tail_recursion` and `builtins.c`. Hence `compare_masks_in_use`.

**`hash_mix` is 7% slower with two instructions fewer in its loop**, 19.0M to 20.4M cycles at all 22 addresses
`tests/placement.py` tries. The seven bytes of `mov eax,ebx; and eax,1; test eax,eax`, replaced in the old binary with nothing else moved:

| in their place | Mcycles |
|---|---|
| `mov; and; test` | 18.73 |
| `mov; and; nop` | 20.04 |
| `nop; test bl,1` | 20.04 |
| `test bl,1; nop` | 20.04 |
| `mov; test al,1; nop` | 20.04 |
| `test bl,1; lea eax,[rax]; nop` | 19.41 |
| the new compiler's loop | 20.04 |

It is not the length, the count of instructions or the form of the `test`: an operation that does nothing, but takes a unit, made the
loop faster, and a useless `lea` there wins half of it back. This is the position effect again ("`hash_mix`: the same instructions in 6.1
or 7.3 cycles"). Kept as it is: code is not padded for it.

## `hash_mix`: the same instructions in 6.1 or 7.3 cycles

`x1.00` of gcc, `x1.08` of clang. The chain `xor, imul, shr, xor` bounds a round at 6 cycles. blitz takes 6.64, clang 6.12.
Every shorter form written by hand was slower as first ordered: `n + (h & 1)` for `lea; test; cmovne` 7.09, without a copy
7.09, with the load folded 7.09. Then 40 orders of each, cycles a round:

| form | as written | best | median | worst |
|---|---|---|---|---|
| blitz's, with `cmovne` | 6.76 | 6.27 | 6.92 | 7.83 |
| `n + (h & 1)` | 7.09 | 6.10 | 7.09 | 7.34 |

So the gap is the position effect of "What the processor does that no manual says", and the forms are not worth
separating until an order can be predicted. `call_in_pressure` and `funnel_mix` are the same case: an order worth 16% and
10% exists for each, and which one it is cannot be told without running it.

## One block of 1000 statements

A block whose statements each read two of the last 40 values took 54s to compile. The splitter relieved the first
overfull point of a block, coloured the function up to five times, and went on to the next point, until its limit of 48
rounds. The allocator's own spilling then did the rest in some 200 more. Billions of instructions to compile it:

| statements | before | cover counted as it goes | every sure point a round | and only new edges added |
|---|---|---|---|---|
| 250 | 5.85 | 3.77 | 0.64 | 0.49 |
| 500 | 113.7 | 23.7 | 1.20 | 0.97 |
| 1000 | not counted | 80.5 | 5.98 | 4.78 |

The code is better too: the 500 statements take 1185 instructions and 258 stack accesses, from 1531 and 578.

**Which points are sure.** A point with more values live than registers has no colouring. One that is over by its
instruction's result may have one, since the result can take an operand's register. Relieving those along with the sure
ones spills for nothing: 17 of 1156 programs changed, and `big_multiply` went from 2 reloads to 8, `heat_grid` from 4 to
10. Relieving only the sure ones at once changes 6 programs and no kernel. The fuzz corpus comes out even: reloads -1.0%,
spills -2.2%, instructions the same.

**An argument passed on the stack is not sure either.** The allocator leaves it in a slot where it does not fit, but only
the value the call names. The splitter reloaded such arguments, each reload then needed a register at the call, and calls
with 20 or more arguments stopped compiling once every point was relieved at once. It now leaves them alone, which over
the 9 fuzz programs it changes is 11.8% fewer reloads.

**Doubling a block does not show the flaw.** 250 to 500 statements cost x3.36 before and x3.08 after, because both sizes
had reached the limit on rounds. One block against the same statements in ten functions gives x12.6 and x4.6, which is what
`tests/run_scaling.sh` checks.

## A copy taken out of every reader, and why only extensions are

`movzx r15,bpl` after a `movzx` load of `bpl` changes nothing, but it is an arithmetic operation. A byte-compare loop
(`byte_copy`) got one from an unrelated change in register choice and went from 7.14M to 11.79M cycles. By editing the binary:

| the loop | M cycles |
|---|---|
| without the `movzx` | 7.15 |
| as built | 11.79 |
| extended in place | 11.76 |
| `mov` instead of `movzx` | 8.87 |

It is the fifth arithmetic operation of a round, and four leave in a cycle. The slots lost to a full back end went from
3M to 27M.

`emit::copies` now has every reader of such an extension read the register it extends, and the extension goes. Doing the
same for plain `mov` copies removes instructions everywhere and is slower: `read_numbers` +12%, `struct_fields` +12%. A
plain copy takes no unit, only a place among the instructions, and those loops are sensitive to places. So plain copies
are still forwarded into addresses alone.

## Jump tables, and what a `switch` shares: 36% on Lua

Lua 5.5 running a script of its own (`~/.cache/blitz-perf/lua-switch/`), whose loop is a `switch` of 85 cases:

| build | M cycles | M instructions |
|---|---|---|
| blitz, cases compared by halves | 108.4 | 532.6 |
| a jump table | 532.9 | 1176.0 |
| + a value several cases need is computed in each of them | 76.3 | 364.4 |
| + it serves every block below, in every case | 69.3 | 318.8 |
| gcc -O2, with tables and without | 42.7, 49.0 | 202.4, 237.8 |
| clang -O2, with tables and without | 51.3, 57.9 | 228.6, 249.1 |

**The table alone made it five times slower.** `class_placement` computes a value in the nearest common dominator of the
blocks that need it. Among compares that is somewhere down the tree. Under one jump to 85 places it is always the block
of the jump, so everything that two cases shared was computed and spilled for each instruction Lua ran. `add_home` now
stops at a `Switch`, whose ways out a run takes one of.

**Then each block of a case computed it again.** `Scope` knew one emitter for each class, the first, so only the first
case shared the value among its blocks. Now every emitter serves the blocks it dominates. That took 6% off Lua's code
and 9.8% off `matmul_arg`.

**A table pays from 8 cases.** Cycles a round of a loop around a `switch` on bytes, `~/.cache/blitz-perf/switch-size/`:

| cases | compares, input never repeats | table | compares, 4096 values repeat | table |
|---|---|---|---|---|
| 4 | 28.6 | 27.4 | 6.6 | 23.5 |
| 8 | 39.1 | 30.4 | 8.0 | 26.9 |
| 16 | 48.5 | 31.9 | 10.5 | 24.4 |

The predictor learns 4096 random values through the compares (0.00 misses a round) and not through the one indirect
jump (0.74). Real input is between the two columns, so the table waits until it clearly wins the first. A table has up to
8 entries for each case, as in gcc; that limit is not measured.

At `-O0` every value had a slot of its own, and `luaV_execute` a frame of 42 KB, which 200 nested calls do not fit in the
stack with. `fast::SlotPool` shares the slots of values that one block names: 15 KB, and 11% less code. gcc -O0 needs 3 KB.

## A function of 26,000 lines: 39 seconds to 3.5

A hunt reported three generated programs as hanging. Each is one function with thousands of blocks, and compiled in 39
seconds. The code was right. Three things grew with the square of the function:

- `coalesce` kept a graph of the merged groups. Each merge wrote the group's new name into the sorted neighbour list of
  every neighbour, and moved the rest of the list each time. That was half of all the time. It now leaves the graph as it is and
  asks whether two groups interfere by reading the edges of the smaller one: 39 seconds to 8.
- `Scope::enter`, in `linearize`, asked of every block that had emitted anything whether it dominates the next one. It
  now walks the dominator tree from the last block to the next.
- Every edge looked for its target's index from the first block on. `cfg::find_block` searches by id, since blocks are nearly always in
  that order.

The last two took 8 seconds to about 3.5. All 1210 outputs of `run_identity.sh` stayed the same, and `big.c` takes 2.5%
fewer instructions. `tests/run_scaling.sh` had no shape with many blocks. It has `branches` now: twice the branches cost
x4.21 before, x2.39 with the first fix alone and x2.16 with all three.

## Nine more passes that grew with the square of the program

Reading the source for scans inside loops named about a dozen suspects, and `tests/explore_scaling.py` measured them:
twenty shapes of program at `n`, `2n` and `4n`. Instructions to compile a doubled program, before and after. The code did
not change in any of 1210 comparisons.

| shape | level | before | after | what it was |
|---|---|---|---|---|
| 1500 early returns | `-O0` | x6.29 | in step | `class_placement` went through everything a value is computed from, for each block that needs it |
| 1500 early returns | `-O1` | x3.76 | in step | the same, `branch_facts` likewise, and `verify::build_cfg` looked for each jump's block from the first on |
| 120 nests of constant length | `-O1` | x5.04 | x2.90 | `unroll` judged every loop again after each one it took apart |
| 300 arrays, 800 stores in a block | `-O0` | x3.2 | in step | `populate_effectful_operands` looked for each store's place from the end of the block |
| 500 divisions | both | x2.9 | in step | `schedule_in_order` looked for each division's results in the whole block |
| 500 calls | `-O1` | x2.78 | in step | `resolve_precoloring_conflicts` compared every two pinned values |
| 1000 `printf` | `-O1` | x2.77 | in step | `flags_dead_after` read on past calls, which end the flags |
| 400 functions, each calling the next | `-O1` | x2.54 | in step | `pure_functions` started over for each function it ruled out |

`class_placement` also visited the deepest blocks first, so each further block moved the home of every shared value up by one.
Nearest the entry first, a home is soon where it ends. Two of the hunt's programs under `BLITZ_STRESS` at `-O0` went
from about 20 seconds to 3, the third from 66 to 14, with the machine less busy the second time.

### The five that were left, and three found after them

Costs of a doubled program, again with the same code in all of 1210 comparisons.

| shape | before | after | what it was |
|---|---|---|---|
| 40 values live over 2400 blocks and calls | x3.76 | in step | each value the splitter moved was looked for in every block, `pressure_of` went through every moved value at every point, and `Pins::into_colours` went through every pin for each call |
| 3200 stores in a block | x3.49 | in step | forwarding and dead-store elimination compared each access with every one pending |
| 2000 stores and loads | x3.05 | in step | the same |
| 480 nests of constant length | x3.26 | x2.24 | `unroll` found all loops again after each nest. A round now takes one loop out of every nest |
| a chain of 1200 dead loads | x2.95 | in step | `dce` took one link a round. What a load reads now counts only once its result does, which finds the chain in one walk |
| 1200 globals stored, then read in as many arms | x4.47 | in step | each block copied all that is known of memory. Tables now share what neither changed |
| 1200 values carried round a loop | x3.71 | x3.2 | at each point the splitter sorted every live value |
| `BLITZ_VERIFY=run` on two of the hunt's programs, `-O1` | over 90 s | 10 s | each target was looked for among the edges of every block |

Grouping accesses by address alone made the globals shape cost 1.29G instructions where the plain list took 0.54G,
since a nested map is dear to copy. The sharing is what pays for the grouping.

What a value carried round a loop still costs is one live set per instruction with all of them in it.

## A float total on the stack because of a call after its loop: 3.8 times

`for (...) sum = sum + a[i]; printf("%d\n", (int)sum);` loaded and stored `sum` every round. A SysV call takes every XMM
register, and the splitter gave a slot to each XMM parameter live into a block that has a call, though this one is converted
before the call and never read again. It now asks what is live past the call. The loop alone, cycles for a run:
49.3M before, 12.9M after, gcc -O2 13.0M. Over the 8 programs of the test suite it changes: 2.4% fewer
instructions, 59% fewer spills. No timed kernel has the shape in its hot loop, which is why none showed it.

A total that *is* read after a call still lives in its slot through the whole loop, where one store on the way out would do.

## Eighteen programs that are not ours

`tests/run_outside_perf.sh`, `-O1` against `-O2` of gcc 14.2 and clang 23.1, baseline x86-64, on the laptop. Blender used a third of the
processor meanwhile, and no row was disturbed.

| program | Mcycles | against gcc | instructions | against clang | instructions |
|---|---|---|---|---|---|
| bzip2 | 2282 | x2.089 | x2.18 | x1.920 | x2.21 |
| cjson | 1662 | x1.112 | x1.10 | x1.058 | x1.08 |
| coremark | 3715 | x1.667 | x1.87 | x2.073 | x2.25 |
| kissfft | 974 | x1.822 | x1.52 | x1.610 | x1.46 |
| lodepng | 1144 | x1.240 | x1.37 | x1.308 | x1.54 |
| lz4 | 3740 | x1.577 | x3.19 | x1.504 | x2.89 |
| miniz | 4891 | x1.645 | x1.73 | x1.635 | x1.72 |
| minimp3 | 1183 | x1.483 | x1.64 | x1.100 | x1.19 |
| monocypher | 1975 | x1.430 | x1.46 | x1.432 | x1.51 |
| qbe | 4719 | x1.586 | x1.57 | x1.660 | x1.61 |
| quickjs | 4447 | x1.733 | x1.68 | x1.790 | x1.78 |
| sqlite | 2406 | x1.301 | x1.48 | x1.280 | x1.51 |
| stb_image | 1488 | x1.222 | x1.32 | x1.371 | x1.57 |
| tweetnacl | 1315 | x1.291 | x1.35 | x2.121 | x2.61 |
| wren | 8457 | x1.151 | x1.30 | x1.165 | x1.35 |
| yyjson | 2880 | x1.466 | x1.59 | x1.465 | x1.59 |
| zlib | 1333 | x1.189 | x1.48 | x1.263 | x1.88 |
| zstd | 4955 | x2.224 | x2.48 | x2.278 | x2.50 |

Geomean `x1.48` of gcc and `x1.52` of clang, where the 40 kernels of `tests/lit/live` say `x0.66` and `x0.87`. No program is
faster than either compiler's.

Mostly it is more instructions, not slower ones. What the profiles show:

- zstd: `memmove` of the C library is 11% of the cycles, `ZSTD_count` 14% as a function of its own that gcc puts in its callers.
  The object code calls `memcpy`, `memset`, `memmove` and `memcmp` 784 times, gcc's 76 times. In yyjson it is 518 against 96, in
  SQLite 1088 against 354.
- lz4 has as many of those calls as gcc's, and three times the instructions. 67% is in `LZ4HC_InsertAndGetWiderMatch`, which gcc
  specializes for its callers: it is `always_inline`, and tinyc ignores that.
- bzip2: 66% in `BZ2_decompress`, against 35% of half as many cycles.
- quickjs: 49% in `JS_CallInternal`, its interpreter loop.
- kissfft: 34% in `sin` and `cos`, which gcc calls as one `sincos`.

### Small copies, `always_inline`, and dead arms

Three changes, timed together with 3 runs of each: `memcpy`, `memmove` and `memset` of up to 64 bytes as loads and stores,
`always_inline` obeyed, and the arms that a constant argument rules out removed as soon as a call is inlined.

| program | against gcc | was | against clang | was |
|---|---|---|---|---|
| bzip2 | x2.069 | x2.089 | x1.898 | x1.920 |
| cjson | x1.092 | x1.112 | x1.056 | x1.058 |
| coremark | x1.628 | x1.667 | x2.032 | x2.073 |
| kissfft | x1.567 | x1.822 | x1.383 | x1.610 |
| lodepng | x1.260 | x1.240 | x1.327 | x1.308 |
| lz4 | x1.237 | x1.577 | x1.194 | x1.504 |
| miniz | x2.058 | x1.645 | x2.029 | x1.635 |
| minimp3 | x1.463 | x1.483 | x1.085 | x1.100 |
| monocypher | x1.421 | x1.430 | x1.422 | x1.432 |
| qbe | x1.575 | x1.586 | x1.658 | x1.660 |
| quickjs | x1.606 | x1.733 | x1.666 | x1.790 |
| sqlite | x1.255 | x1.301 | x1.241 | x1.280 |
| stb_image | x1.222 | x1.222 | x1.372 | x1.371 |
| tweetnacl | x1.292 | x1.291 | x2.127 | x2.121 |
| wren | x1.132 | x1.151 | x1.144 | x1.165 |
| yyjson | x1.166 | x1.466 | x1.166 | x1.465 |
| zlib | x1.180 | x1.189 | x1.251 | x1.263 |
| zstd | x1.359 | x2.224 | x1.379 | x2.278 |

Geomean `x1.40` of gcc from `x1.48`, `x1.43` of clang from `x1.52`. The calls of `memcpy` and its like in zstd's object code went from
784 to 117, in SQLite's from 1088 to 615.

- **`always_inline` without the dead arms made lz4 five times as large** (75 KB to 368 KB): each copy of a body kept every arm
  until after extraction. With them removed right away it is 221 KB, one function of it 13.7 KB instead of 67.0 KB, and
  compiling takes less than before (zstd 7.4G instructions to 6.2G, SQLite 98.9G to 95.7G).
- The inliner passed what is live behind a call through the parameters of the block there. That hid constants, and nothing
  needed it, since the block before the call dominates the one behind it.
- A constant that is found by evaluating must not be merged with the class it was found for: `0 * x` is 0, and the class of 0
  would then be computed from itself, which LICM follows without end.
- **miniz is slower by a quarter with 3% fewer instructions.** The time is in `tinfl_decompress`, where values go from slot to
  slot. The build before the dead arms went took 373M cycles there, the one
  after 838M, and that one without the small copies 497M.

### Spilled values that share a slot

Every parameter of a join that lives in the frame had a slot of its own, so a variable on the stack was copied from slot to
slot at each join. `compile::slot_sharing` joins the two ends of such a copy and colours the rest. 3 runs of each:

| program | against gcc | was | against clang | was |
|---|---|---|---|---|
| bzip2 | x1.133 | x2.069 | x1.041 | x1.898 |
| cjson | x1.087 | x1.092 | x1.054 | x1.056 |
| coremark | x1.638 | x1.628 | x2.041 | x2.032 |
| kissfft | x1.567 | x1.567 | x1.382 | x1.383 |
| lodepng | x1.249 | x1.260 | x1.319 | x1.327 |
| lz4 | x1.229 | x1.237 | x1.179 | x1.194 |
| miniz | x1.164 | x2.058 | x1.149 | x2.029 |
| minimp3 | x1.458 | x1.463 | x1.082 | x1.085 |
| monocypher | x1.383 | x1.421 | x1.388 | x1.422 |
| qbe | x1.568 | x1.575 | x1.650 | x1.658 |
| quickjs | x1.644 | x1.606 | x1.684 | x1.666 |
| sqlite | x1.233 | x1.255 | x1.208 | x1.241 |
| stb_image | x1.229 | x1.222 | x1.379 | x1.372 |
| tweetnacl | x1.287 | x1.292 | x2.120 | x2.127 |
| wren | x1.144 | x1.132 | x1.169 | x1.144 |
| yyjson | x1.130 | x1.166 | x1.129 | x1.166 |
| zlib | x1.179 | x1.180 | x1.250 | x1.251 |
| zstd | x1.348 | x1.359 | x1.370 | x1.379 |

Geomean `x1.30` of gcc from `x1.40`, `x1.34` of clang from `x1.43`. The kernels whose code changed moved by 0.4% at most: none
of them has the shape.

| function | copies from slot to slot | instructions | frame in bytes |
|---|---|---|---|
| miniz `tinfl_decompress` | 3310 to 89 | 10120 to 3536 | 17056 to 400 |
| bzip2 `BZ2_decompress` | 3723 to 16 | 11681 to 4220 | 8616 to 232 |
| lz4 `LZ4HC_compress_generic_internal` | 342 to 82 | 14636 to 14158 | 7928 to 3064 |
| SQLite `sqlite3VdbeExec` | 37 to 37 | 12839 to 12871 | 4744 to 1464 |

- **Compiling costs 1.9% to 2.3% more instructions** on zstd and SQLite.
- **Lua does not change** (54.4M cycles to 54.2M). `trap` is still in two slots, so what keeps them apart is not the numbering.
- **QuickJS takes 2 to 3% more cycles with fewer instructions**, repeatably, and the cause is not known. Only the order of the slots in the
  frame matters: joined and not coloured it is `x1.62` with the most used slots first and `x1.65` in the order they were made, and joined and
  coloured `x1.65` and `x1.66`. Before, it was `x1.60`.
