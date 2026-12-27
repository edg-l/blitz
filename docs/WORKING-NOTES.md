# Roadmap and working notes

The one plan: where blitz stands, what is next in order, and how to work. Forward-looking
only. Finished work is deleted from here; what it measured is in `docs/MEASURED.md`,
and what is settled is in `docs/DECISIONS.md`.

**Picking this up**: read this file, take the first open item, and do its "first" line.
Nothing else is needed to start, except `docs/REGALLOC.md` before touching the
allocator, the splitter or block parameters, and `docs/DEBUGGING.md` when an answer is
wrong.

## Next, in this order

1. **What clang does better** ([measured](MEASURED.md#what-clang-has-that-blitz-has-not-45-builds-of-four-programs)). The target for each program is
   whichever of gcc and clang is faster. In this order:
   - **Inlining.** clang puts `stbiw__jpg_writeBits` (6% of `stb_image`), `stbi__get8` (4%), `inflateHuffmanBlock`, `__js_free` and `js_free_shape` in their callers and
     blitz calls them. *First*: find which rule refuses each, and time the 18 programs with that rule lifted before choosing a new one.
   - **Sums of signed bytes, of absolute values, and the Paeth filter in vectors**: 3 to 5 times slower than clang's. `vectorize` gives up with "a value that is not lane-wise".
   - `tweetnacl`'s `M`, 28% of that program: a 16 by 16 nest that clang writes out in full. It waits for the decision on unrolling below.
2. **The functions that lose most, one at a time** (`tests/function_gaps.py`). What a program gains with gcc's version of one function:
   `BZ2_decompress` 6.2% of `bzip2`, which is then faster than gcc's, `encodeLZ77` 5.6% of `lodepng`, `stbi_write_png_to_mem` 4.3% of `stb_image`, `ZSTD_compressBlock_opt2` 4.1% of `zstd`.
   *First*: `BZ2_decompress`, where ours runs 149M more instructions. Its bit reader loads `s->strm` again for each of three updates, copies `zn` before each use and keeps `zvec` in a slot.
   Edit those in its assembly one at a time and then all at once, since no flaw may show alone. `stbi_write_png_to_mem` runs only 1% more instructions than gcc's,
   so its 4% is in their order or in what they wait for. Do not go by where samples pile up ([measured](MEASURED.md#a-value-that-ways-into-a-join-leave-in-a-slot-worth-nothing)).
3. **The arithmetic opcodes of `quickjs`, `x1.24` of gcc**: `JS_CallInternal` has 60% of the gap, and `mul`, `add`, `div`, `sub` and `mod` are 29% of that.
   Fetching, copies, spill stores and float bits through memory were each taken out and moved nothing. *First*: put `OP_mul` beside gcc's, whose samples
   may be counted under another opcode where it shares code, and price a hand-made form. Compare builds at a dozen addresses over 64 KB, since some cost
   8% ([measured](MEASURED.md#the-bits-of-a-float-went-through-memory-wren--1-quickjs-nothing)). Use the arguments `1 2 12`, never `12` alone, which times the start.

## Where it stands

- **`x0.66` against `gcc -O2` (14.2), `x0.87` against `clang -O2` (23.1)**: cycles, geomean over
  the 40 `live` kernels (`bash tests/run_perf.sh`), on the OMEN laptop (Zen 4 Ryzen 9 7940HS).
  By age: the first 24 are `x0.72` and `x0.89`; `matmul_arg`, `global_random`, `clamp` and `min_max`
  `x0.46` and `x0.84`; the last 12 `x0.62` and `x0.84`, but **`x1.02` and `x1.01` without
  `blend_pixels`, `heat_grid`, `particles` and `best_position`**, which blitz vectorizes and `gcc -O2` does not, **and
  `crc_bits`**, which it reads from tables. Those 12 were chosen for what the others lacked, before anything was timed, and
  began at `x1.25` and `x1.67`: that is the closest there is to code nobody tuned for. Compare a new figure only with one
  over the same kernels.
  gcc 16.2 averaged the same as 14.2 over the first 24 (`PERF_CC="gcc gcc-16 clang"`, before blocks were joined), but
  beat blitz where 14.2 did not: `float_convert` (`x1.13`), `call_in_pressure` (`x1.09`), `state_machine` (`x1.06`).
  `byte_copy`'s `x0.63` against gcc is partly where its loop landed (`docs/MEASURED.md`).
- **`x1.08` against `gcc -O2`, `x1.10` against `clang -O2` (23.1), over the 18 programs that are not ours.** clang is `x0.98` of gcc there. blitz beats it on `minimp3` (`x0.83`),
  `kissfft` and `bzip2` (`x0.96`). It loses most on `quickjs` (`x1.40`, at an address that is unlucky for ours), `stb_image` (`x1.32`), `tweetnacl` (`x1.28`), `lodepng` (`x1.18`) and `qbe` (`x1.15`).
  Most of `docs/MEASURED.md` is from a Zen 3 Ryzen 5 5600 and clang 21: compare
  a new timing only with one from the same machine.
- **Faster than gcc on these kernels is not faster than gcc**: 18 programs that are not ours take `x1.08` its cycles.
  The kernels are small, they are ours, and most mask their totals to stay clear of overflow, which blitz optimizes
  and gcc does not. That alone is worth 5.9% here.
- **The e-graph earns its place as the instruction selector**, not yet as a source of
  speed gcc cannot reach. Better choices of form and order were searched exhaustively
  and are worth 2.0% to 2.2%, under the 3% set for building on it.
- **Compile time**: the 6048-line `~/.cache/blitz-perf/inputs/big.c` takes
  0.22s at `-O1`. The profile is flat: SCCP, the rewrite, linearization and allocation
  at about 10% each, no function above about 4% itself. `tests/run_scaling.sh` is the gate:
  it compiles 100 loops and 200 loops in one function and fails when the second costs more
  than `x2.3`, the same for 1500 and 3000 branches, and one block of 500 statements against ten of 50. It sees a table rebuilt per loop, and not a pass that is slow but linear,
  so count `perf stat -e instructions:u` on `big.c` after adding a pass.
  `tests/explore_scaling.py --check` runs with it and doubles each of its shapes. What still grows faster than the
  function is in item 6. `bash tests/profile.sh <src> [flags]` is the way in; it symbolizes with
  `--no-inline`, because the inlined frames perf otherwise reports credit the wrong pass.

## Waiting for Edgar

- **Unrolling scalar loops**, which makes code larger. `clang -O2` does it where the count is known, and it is
  what is left on `nested_carried`: 18.1M cycles with everything else done by hand, 15.0M in clang's code,
  which runs three rounds at a time. On `early_exit` it is all of the gap: 49.7M cycles, 36.2M with four rounds a jump, by hand.
  On `transpose` too: 1.33 cycles an element, 1.07 with two a round ([measured](MEASURED.md#transposes-column-walk-against-clang-the-jump-is-the-gap)).
- **A division that a loop does not change stays in it** unless the loop's header computes it, since the loop may not run
  (`compile/traps.rs`). In a loop with a constant number of rounds, or behind the test in front of one, it could move out where
  its block runs every round. Such a loop is not vectorized either. *First*: count them in Lua, zlib and the kernels.
- **Signed overflow as undefined**, which C allows and gcc and clang use. blitz's additions wrap, so an `int` index
  that is not the loop's own tested counter is extended to 64 bits every round. The IR would need an addition that
  promises not to wrap, and tinyc would emit it for `int`. A program that overflows on purpose would change its answer.
  Worth 7.6% on `sieve` by hand ([measured](MEASURED.md#what-sieve-still-pays-an-index-extended-every-round)).

## Roadmap

A known bug comes before any item here. In order: the features a real program or kernel needs
come first, then speed, then what waits for a use.

### Features

1. **Atomics: what is left**, each only when a program needs it. A constant operand still goes through a
  register (`lock add [m], 5`), one bit is not set and tested with `lock bts`, and nothing wider than 64 bits
  is atomic (`cmpxchg16b`). A full fence is `mfence`: time it against a locked `or` of the stack, which
  other compilers prefer.

2. **Debug info: what is left**, each only when someone needs it. `tinyc -g` has backtraces, lines
  and inlined calls at both levels, and variables with their types at `-O0`.
  - **Names from `typedef` and `enum`.** tinyc resolves both while parsing, so gdb shows `unsigned char` and `int`.
  - **Variables at `-O1`.** *First*: a mark in the CFG, "`x` is this class from here on", for
    parameters and scalars. A class survives every rewrite, so the rules need nothing. The mark
    must not keep a value alive, or `-g` changes the code. The inliner and the loop passes copy
    or drop marks, and a dropped one ends the variable's range ("optimized out"). The allocator
    reports where each value is over time, for location lists, and the machine-code passes must
    keep that true. `run_variables.sh` can check it: "optimized out" passes, a wrong value fails.
  - Types tinyc has no use for: variants for tagged enums, unions, typedefs.
  - An array of variable length is shown as a pointer. Its type needs a bound that names the variable with the length.
  - Columns in the line table, for stepping within a line.

3. **Bare-metal code: what is left**, each only when a program needs it. `tests/kernel/kernel.c`
  boots under QEMU in the top 2 GiB, takes interrupts and prints. Code reaches everything
  relative to RIP, so it needs no kernel code model to run there. `asm` statements have no
  `asm goto`, no operand in an XMM register and one result in a register (tinyc stores the
  others to a slot). `Instruction` has the eight instructions the kernel uses; one more is a line in
  `src/ir/instruction.rs`. `syscall` entries and thread switches are machine code.

4. **Extensions of C and the IR: what is left**, each only when a program needs it.
  - `a + b` of two registers' width computes its low half twice, by `lea` for the value and by `add` for the carry, when an
    operand is not dead. *First*: find why the pair's first result is not used for the sum in `tests/lit/arithmetic/int128.c`'s `add`.
  - **Vectors of 32 bytes** (`vectorize/ymm.rs`) are not made for a loop that keeps a position, one that gathers its lanes, or in
    a function of or with calls in the Microsoft convention. Accesses that do not move by one vector a round (records,
    counting down) are done as two halves. `vcvtdq2pd` of 32 bytes is not selected, nor `vpbroadcastd` from memory. A 16-byte
    operation is still emitted as `movaps` and a two-operand form where three operands would save the copy. The induction
    vector's step is doubled inside the loop. *First*: three operands for the 16-byte operations of a function that has
    32-byte ones.
  - Of SSE4.1, `pblendvb`, `pblendw`, `pmovzx` and `pmovsx` are not selected, nor SSSE3's `pshufb`.
  - `popcnt`, `lzcnt`, `andn` and the shifts of BMI2 can read memory, and only the register forms are emitted. `mulx`, `adcx`, `pdep`,
    `pext` and `bextr` are not selected. A `popcount` written out by hand is not recognized.
  - Landing pads for exceptions are not in the IR.
  - Code loaded into memory (`emit/jit.rs`) has no thread-local variables, no constructors, and no unwind tables for the
    process: a backtrace ends at it. The tables are made already (`eh_frame`), and `__register_frame` would take them.
  - Thread-local variables of a library are found by a call each time. The descriptors (`-mtls-dialect=gnu2`) are cheaper.
  - tinyc: `__int128` with `ms_abi`, `volatile`, in a bit-field, in a `switch` or in the overflow built-ins; an array of variable
    length as a `typedef`, behind a pointer, or varying in more than its first dimension.

### Speed

Two threads run through it: close the gaps where the cause is known, and find
where one target and one e-graph can do what gcc and clang do not. Item 7 comes first: its programs are the ranking that counts.

5. **Every kernel within 3% of the faster of gcc and clang, or an entry in `docs/MEASURED.md`** with the cause, what was
  tried and the cycles it gave. Worst first, general fixes only. Entries exist for `early_exit`, `nested_carried`,
  `crc_bits`, `big_multiply`, `funnel_mix`, `transpose`, `tail_recursion`, `sieve`, `hash_mix` and `call_in_pressure`. Open:
  - `sort_search`: `x1.05` of gcc in two rankings. Noise is 3 to 4% on it.
  - `pointer_chase`: `x1.05` of both, the same noise. It has also measured `x1.00` and `x0.93`.
  - `edit_distance`, `x1.06` of clang: "A counter is worth removing". A compare that becomes 0 or 1 is a `cmovne` with
    both constants loaded, and `setne` over a zero made by `xor` ahead of the compare is worth 3%.
  - `struct_fields`: `x1.04` of clang.
  *First*: `edit_distance`. Time by hand `setne` over a zero made by `xor` ahead of the compare, then `struct_fields` against
  clang's loop. The games and renders on this laptop disturb timings: repeat rows marked `disturbed`.
  Where a hot loop is slower than its instructions explain, try another order before anything else
  (`docs/MEASURED.md`, "What the processor does that no manual says").

6. **Compile time that grows faster than the program.** `python3 tests/explore_scaling.py` ranks the shapes, and one is
  left: `loop_carried`, x3.2 a doubling, with 1200 values carried round one loop. Each instruction there has all of them live, and
  the splitter ranks them at each overfull point (`ParamRouter::relieve_point`, `victims::relieve`). *First*: find out whether a real
  program comes near it, since a few hundred values cost under a second.

  **One large block.** 1000 statements that keep 40 values in use take 0.5s, 2000 five times that
  (`docs/MEASURED.md`, "One block of 1000 statements"). What is left is five colourings a round where the first does
  not fit. *First*: count how often the four that undo coalescing fit where the first did not.

7. **Programs that are not ours: `x1.14` of `gcc -O2`** over 18 of them, each but `coremark` slower than it
  (`bash tests/run_outside_perf.sh build`, then `cpu-turn --alone bash tests/run_outside_perf.sh time`; builds against each other with `tests/compare_outside.py`). The tables and the profiles are in `docs/MEASURED.md`, "Eighteen programs that are not
  ours". In order of what the profiles show:
  - `quickjs`, `x1.24`: half is its interpreter loop. The order of the slots in the
    frame is worth 3% there, for a reason not found.
  - `minimp3`, `x1.13`: what one lane of a vector on the stack holds is read back from memory.
  - `kissfft`, `x1.15`: its loops load each `float` again for every product, and `sin` and `cos` in different blocks stay two calls.
  - **More of what the C library's functions are known to do**, by calls in blitz's code against gcc's: `strlen` elsewhere (SQLite 219 against 160), the result of `malloc` overlaps
    nothing else. `memcmp` of a constant size is rare in all 18.
  **Lua is 1.2 times slower than gcc's**: 86.9M cycles against 71.3M, with its `goto *` loop ("`goto *` in Lua" in
  `docs/MEASURED.md`). An opcode with a slow path has a join before the test that reads `trap`, so `trap` is stored once for nothing:
  a rule would have to weigh a set of parameters at once. Then the address computed
  for one store, and the jump to a jump. In `~/.cache/blitz-perf/lua-goto/`, `tinyc lua-goto.c -O1 -c -o x.o &&
  gcc x.o -no-pie -o x -lm` builds it, timed with the arguments `$(seq 1 40)`. The script runs for about 10 ms, so
  `perf record` is throttled on it and its shares are wrong: `long/` has one that runs 60 times as long.

8. **Vectorizer: what is left.** Legality is one rule
  (`compile::dependence::overlap_checks`), pointers that may overlap are compared on entry
  (`overlap_checks`) when both move at one speed, records are access groups, any
  add/and/or/xor reduction chain is recognized and 32-bit lanes multiply.
  An `if` becomes a mask (`vectorize/flatten.rs`), and a store in one arm puts back what was there. Still refused:
  a store under an `if` with no `else` through a pointer (the memory may be read-only, or another
  thread's; a masked store needs AVX), a load there that nothing outside it repeats, a way out of the loop, a compare of 64-bit values (SSE2 has
  none), a store at a stride no interleave
  covers (`transpose`'s column walk, 128 bytes, which `gcc -O2` and `clang -O2`
  leave scalar too), an access running against the counter (`a[n - i]`, which
  needs its lanes reversed with `pshufd`), a value that is not
  lane-wise (division, a load through an index array), recurrences that are not reductions,
  and two pointers that may overlap and move at different strides.
  Outer loops holding one inner loop are done too (`vectorize/outer.rs`),
  with the inner loop storing nothing and every load apart from every store, proved or
  compared as ranges on entry (`vectorize/ranges.rs`). Not reachable yet: the last position of the largest (`>=`), a position other than the
  counter itself, and a largest of 64-bit or floating-point values. An outer loop's chains still have
  to be free of branches.
  A counter can be signed, unsigned or run until it meets its limit, and can end at a value
  known only at run time. Refused: a runtime limit counted down to.
  Floats have lanes of their own (`FloatLanes`). One total over a loop of floats stays scalar, since adding
  in another order changes the result. Not there yet: conversions between floats and
  integers or of one width to the other, and choices by a float where an integer of another width is stored.
  A narrow store computed from a wider value goes through lanes twice as wide (`vectorize/widen.rs`). Not there yet:
  the loop's counter, a `Select` or a reduction in the wide lanes, and values needing four times the width.
  *First*: a largest of 64-bit or floating-point values, by hand.

### Small, each measured or seen once

- A sum nested to the right, `t15 + (t14 + (... + t0))`, computes all its terms before the first addition: 76
  instructions with 10 on the stack for fifteen bit tests, where the same sum nested to the left takes 61 and none.
  *First*: order an operation's operands by how many registers each needs, the larger first, when the block is
  linearized, and see whether `compile::list_schedule` keeps it.
- A loop that counts down, `while (n > 0) { ...; n = n - 1; }`, closes on `lea`, `test`, `jg` where `sub`, `jg` has
  the flags. Worth 14% on `tail_recursion`, which then beats clang (9.05M cycles against 9.32M). It is sound
  where the value counted down from is known not to be negative, as inside the loop's own test, since
  `x - k` cannot wrap then. The test on the back edge appears only when `compile::rotate` copies it into finished machine code, where
  that is no longer known. *First*: rotate in the IR, before the rewrite, then let `branch_cond::run_zero_tests` take
  the signed conditions a dominating branch proves.
- `compile::xor_tables` and `compile::linear_loop` give up where two tables of 16 do not do, as for 16 steps in one go. Cut
  into pieces of 8 steps, such a chain would share one pair of tables.
- A formula's trip count reaches its uses as `lea r8d, [rdi]`, a copy that costs a register,
  where the count is the counter's own start (`tail_recursion`'s `main`).
- `compile::closed_form` refuses `i <= n` with `n` unknown, which never ends for the largest
  `n`. C rules that input out for a signed counter and the IR has no way to say so (`nsw`).
- An `and 0xff` before a byte store, which the store's truncation makes redundant.
- A byte load widened into a different register: `movzx ecx, byte [m]; ...; movzx eax, cl`.
  `emit::dead_inst` drops the second only when both name one register, so the two
  values would have to be coalesced.
- `cmp` of the same operands twice in `mixed_width`'s inner loop, with an `lea` between
  that writes no flags.
- A 64-bit store of a small constant through a register (`tests/lit/asm/store_imm.c`).
- A byte or word updated in place: `emit::mem_fold` leaves three instructions because
  the flags differ.
- A first load that `compile::carry` puts behind the loop's test leaves the test twice on the way in, and the second is known.
- A total behind a pointer is still stored every round. Moving the store behind the loop needs to know what the loop's loads
  overlap, which C's rule on types would say. Worth 1.3% on CoreMark.
- An `or`, `xor`, `add` or shift followed by a `test` of its result. The peephole drops the `test` behind an `and` alone: `add`
  sets carry and overflow otherwise, so only `==` and `!=` could read its flags. *First*: count the pairs in the outside programs.
- `BLITZ_DEBUG=waste` lists what is left over the `live` kernels: mostly register copies
  whose value could have been computed in place, and loops closed by a `jmp`.
- `BLITZ_VERIFY` does not check that loads and stores keep their order.
- `compare_perf.sh` cannot tell a slower loop from the same loop at a worse address. When
  the hot loop's bytes are identical, time it at several offsets and say so.
- `tests/mutants.py` lists about 320 conditions no test program ever turns. Most are shape
  checks (`children.len()`). Worth a program each: `lsr::safe_bound`'s refusals, a record field
  that straddles an element (`vectorize/group.rs`, `groups_of`), and the shapes
  `vectorize/outer.rs` turns away.
- The splitter may pick an ALU pair VReg as a victim: correct, possibly wasteful.

Not on this list: spill traffic. 28 of the 1022 innermost-loop instructions over the
`live` kernels touch the stack, and removing 18 of them moved no cycles.

### Ideas, unmeasured

- **A hunt that learns.** Mutate the saved programs in `tests/fuzz/corpus/` and `tests/lit/`,
  which start nearer to trouble than a new program. Or keep any random IR function that
  reaches new compiler code and mutate it further; `irfuzz` runs in one process, so it is
  the place to start. Judge either the way `docs/MEASURED.md` judged `BLITZ_STRESS`: put
  fixed bugs back and count catches. Worth it once `tests/hunt.sh` stops finding things.

Not scheduled. The first step for any of them is to measure what it is worth.

- Why swapping two independent instructions moves a tight loop 6.5%. `llvm-mca` does not
  see it. Knowing would reopen choosing form and order together, worth 7% to 8% on three
  kernels.
- Memory analysis across blocks (memory SSA): forwarding, DSE and dead-load
  elimination are intra-block. Count what they decline for want of it first. A
  call also clobbers every stack slot, including ones whose address never escapes.
- The loop index and its zero extension in one register: needs Chaitin's move rule
  (a copy's two ends do not interfere) and a proof that the index's upper half is
  zero. The `mov r32,r32` left there is eliminated at rename, so expect little.
- Narrowing by width, `(min_bits, signed)` per class: `(uint8_t)x + 1` need not
  promote to `i32`. Needs a cost model that sees the critical path.
- `nsw`/`nuw` op flags, a prerequisite for the signed rewrites `docs/DECISIONS.md`
  rejects. Count how often their patterns occur first.
- Rematerializing long-lived constants instead of holding a register: one
  `Iconst(3)` can span twenty blocks. A splitter pre-pass at cross-block uses was
  sound but its segment points went stale when coalescing moved instructions;
  re-emitting per block failed 62 lit tests. `StackAddr`/`GlobalAddr` defeat
  `build_mem_addr`'s folding, and a terminator use needs a copy at block end.
- The splitter's victim choice (`split::score_victim`) cannot tell a value read
  twice from one read twenty times. The Chaitin ratio is closed: 35 regressed
  codesize rows against 12, tried three times.
- A float total that is read after a call stays in its slot through its whole loop, about 3.8 times the cycles of a
  register. Splitting at the loop's way out would fix it. Count how many programs have one first.
- Allocator: hints for return and argument registers, splits at loop boundaries,
  more remat shapes, per-parameter precoloring in blocks that call.
- Branch layout beyond loops: a diamond's arms are ordered by RPO position.
- A `subsume` marker so an isel rule's result replaces the generic node.
- `bt`.
- A bit scan whose result is returned is computed in one register and copied to `rax`.
- Correctness: an audit for facts derived in two places; `gen_c.py` generating structs, which would also let the corpus price
  offset-aware alias analysis.
- Diagnostics, built when an absence next costs a session: `f0:v14` instead of a
  bare `v14` in dumps, a `BLITZ_DEBUG=spill` category (read the choice off the
  list the colouring ran on, not off the result).
- tinyc, only where it blocks an experiment: `ms_abi` functions with `...`.
- Tidying: comments in `egraph/cost.rs` naming a `Balanced` goal that no longer exists.

### Later

- **Windows programs**, once blitz has a use there. The convention is in (`CallConv::Win64`), and
  machine code needs nothing else. *First*: a COFF object writer beside `emit/elf.rs`, the
  convention as a default of the whole module, and a stack probe for frames over a page,
  linked with `lld-link` or mingw and run under Wine. Then unwind tables in `.pdata` and `.xdata`,
  which allow fewer shapes of prologue and epilogue than DWARF does. tinyc needs a target
  setting: `long` has 32 bits there, and a struct by value follows other rules. Thread-local
  variables and CodeView debug info can wait. It is a second platform to test with every change.

## How to work

**Before building an optimization, measure what it could be worth.** Edit the C by hand,
force the form (`BLITZ_FORCE`), or patch the binary, and time that. It costs minutes, and
it has killed more ideas than implementing them has. Under 3% over the kernels it is aimed
at, record it and move on.

**When a form that should win loses, read the code first.** Two copy bugs made `cmov`
conversion look 14.5% slower; with them fixed it was a gain.

**One change per measurement.** Moving code by a few bytes can swing a kernel by 10% to 50%
on its own. Read `stalled-cycles-frontend` beside cycles, and shift the code
(`tests/explore_forms.py` does) before believing a surprise.

| to answer | run |
| --- | --- |
| Is everything still right? | `CARGO="cargo gc" bash tests/gates.sh [--full]`, before every push, once for a batch; `--full` adds the fuzz sweep |
| Are there bugs nobody has hit yet? | `bash tests/hunt.sh [minutes] [programs\|passes\|ir\|bytes]`, only when Edgar asks for it |
| Which checks could go without a test noticing? | `CARGO="cargo gc" python3 tests/mutants.py [minutes] [path]`, only when Edgar asks for it. It runs broken compilers, so keep its memory cap |
| Is it faster? | `KERNELS="a b" bash tests/compare_perf.sh <ref-tinyc> [new] [rounds]`; copy the reference out of `target/` first |
| Did the output change at all? | `bash tests/run_identity.sh <ref> <new>`, which also names the kernels to time |
| Where do we stand on programs that are not ours? | `bash tests/run_outside_perf.sh build`, then `cpu-turn --alone bash tests/run_outside_perf.sh time` |
| Where do we stand on the kernels? | `bash tests/run_perf.sh`; `PERF_NOVEC=1` turns the references' vectorizers off and shows the scalar gap |
| What would better forms or orders give? | `python3 tests/explore_forms.py <kernel>` |

The timers share `tests/cycles.py`, which picks a quiet core, repeats runs that something else
disturbed and marks what it could not get clean. The machine runs other services, so trust a
row without `disturbed`, and re-time one with it.

A new pass gets a `BLITZ_PASSES` name, a line in `docs/LAYOUT.md`, a lit test, and random
programs of the shape it consumes: a gap in the generators hid 682 failures of 1000 once.
Save any failing program under `tests/fuzz/corpus/` before chasing it. A fixed bug gets a
regression test that fails without the fix.

Before a release, and after a large change to the allocator, ask Edgar for a hunt. The gates use
the same seeds every run, and 0.2.1 shipped a crash they could not see.
