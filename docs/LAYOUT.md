# Layout

Where things live and the order the pipeline runs them. Each module's own doc
comment says what it does; this is the map. Update it in the same commit as a
module, script or tool that is added or moved.

## Pipeline

```
Source (C via tinyc)
  -> IR construction (CFG of BasicBlocks with effectful ops; pure ops in e-graph)
  -> Self tail calls to loops (-O1; before inlining, which refuses a recursive
     function)
  -> Cycles of tail calls to loops (-O1; functions that call each other in tail
     position, inlined into one of them)
  -> Function inlining (-O1; off at -O0)
  -> DCE pass 1 (both levels; unreachable block elimination after inlining)
  -> Store joining (-O1; stores to one address that end every way into a join
     become one store at the join; before forwarding, which hands its value on,
     and again after SCCP)
  -> Store-to-load / load-to-load forwarding (-O1; intra-block)
  -> Dead store elimination (-O1; intra-block)
  -> Branch on a materialized condition (-O1; a branch testing `select(c, 1,
     0)` against zero, as a frontend builds `x = a < b; if (x)` and `&&`,
     reads `c` itself)
  -> Loop specialization (-O1; a loop driven by a state variable copied once
     per state, before if-conversion turns the next-state choice into a
     `Select` no branch can be decided from)
  -> If-conversion (-O1; a branch whose arms only pass the join a constant,
     a parameter or an earlier load's or call's result becomes a jump passing
     a `Select`, whose machine form the rewrite then chooses)
  -> SCCP (-O1; block parameters whose incoming values are one value, a
     constant or any other, removed: before the vectorizer and LICM, so a
     value a loop carries unchanged is invariant to them -- an outer counter
     threaded through an inner header is one -- and again after the rewrite,
     which then runs again)
  -> Unrolling (-O1; one copy of the body per iteration, for a short innermost
     loop that is alone in the one around it, and for a short outer loop whose
     counter an inner loop steps or multiplies by; after SCCP, which runs again
     on the copies)
  -> Mask sinking (-O1; a running total masked every iteration is masked where
     it is read; after if-conversion, before the vectorizer)
  -> Closed forms (-O1; a loop that only counts and sums is replaced by what it
     computes; after mask sinking, before the vectorizer)
  -> Vectorization (-O1; a counted loop whose stores are lane-wise gets a
     16-byte vector loop spliced in front of it, the scalar loop left as the
     tail; pointers that may overlap are compared on entry; a loop holding one
     inner loop is done a vector of outer iterations at a time)
  -> LICM (-O1; runs on the raw e-graph, BEFORE the rewrite)
  -> Loop-carried forwarding (-O1; a load of what the previous iteration
     stored takes it from a register; after LICM, whose preheaders it uses)
  -> Loop strength reduction (-O1; an address or a multiple of the counter
     becomes a value the loop carries and steps)
  -> Index range (-O1; a counting loop's index proved non-negative from its
     exit test, recorded as a known-zero sign bit so `sext` becomes `zext`)
  -> E-graph rewrite (`egraph::build::rebuild_with_rules`: the graph copied
     children first into a fresh one, every rule -- algebraic, strength,
     distributive, isel, addressing, known bits -- running once on each node as
     it is created; a constant ends a node's rewriting)
  -> Cost-based extraction (a constant operand of a machine op is charged the
     `mov` that fills its register; immediates ride on the op, including the
     non-two-address `imul dst, src, imm`)
  -> DCE pass 2 (optional; constant branch folding, unreachable blocks, dead loads)
  -> VReg linearization (and block arguments committed to VRegs in the CFG)
  -> Trivial block-parameter removal (both levels; re-extracts and
     linearizes AGAIN over the reduced CFG)
  -> DAG scheduling with barrier groups (effectful op ordering)
  -> Flags rematerialization (both levels; a comparison re-emitted wherever
     EFLAGS was written between it and its consumer, before allocation so the
     compare's operands are live there)
  -> Pressure-driven live-range splitting (-O1 only, and only where the
     coloring below actually fails; remat / slot-spill plan)
  -> Register allocation (-O1: function-scope Chaitin-Briggs coloring with a
     spill loop.  -O0: every value in a frame slot, registers borrowed one
     instruction at a time)
  -> Terminator lowering + VReg-to-phys rewrite
  -> Op -> x86 MachInst lowering (X86CmpI and dead-diff X86Sub handled here)
  -> Peephole (-O1; per block, the terminator's leading instructions as context)
  -> Block layout (a greedy trace: the loop body follows its header, so the
     header's conditional leaves the loop and the fallthrough enters it)
  -> Loop rotation (-O1; the header's test copied onto the back edge, so the
     back edge is the conditional and no unconditional jmp closes the loop)
  -> Return-tail duplication (-O1; a jump to a short block that returns becomes
     a copy of it)
  -> Dead-instruction removal (-O1; a register write nothing reads, which is
     what address folding leaves behind) and memory updates folded into one
     instruction (-O1)
  -> Loop placement (-O1; each loop header padded onto a 16-byte boundary,
     then moved by whole 16-byte steps where that leaves fewer branches past
     the op cache's limit in the 64-byte lines the loop touches; before
     relaxation so the padding is counted by it)
  -> Branch relaxation
  -> ELF emission
```

**IR dual representation**: the CFG (`func.blocks`) holds effectful ops (Load, Store, Sync for a volatile or atomic access or machine code, Call, Branch, Jump, Ret) and control flow structure. The e-graph holds pure ops (arithmetic, constants, comparisons). Effectful ops reference pure values via ClassId. LICM operates on the CFG for loop detection and preheader insertion, and walks e-graph children for invariance checking.

## Source

- `src/ir/` -- IR types: `Type` (including `V128`, whose `reg_class()` is what the allocator, splitter and ABI ask instead of `is_float`), `CondCode`, `EffectfulOp`, function/block structures, `source.rs` (what debuggers are told: lines, scopes, variables and types), `machine_code.rs` (code from outside the compiler that a function runs, and the registers it takes), `xor_table.rs` (`XorTable`, the table a `PureOp::Lookup` reads), `switch.rs` (`FunctionBuilder::switch`: tables, and the search among them), `vector.rs` (`Lanes` and `FloatLanes`, the pure `VecOp`s and the SSE2 `SseOp`s), and
  `Op` = `PureOp` (generic IR, must be lowered before extraction) | `MachOp` (x86 forms)
  | `PseudoOp` (schedule-level: spill traffic, barriers, terminator args). A new op states its
  type in `op/typing.rs` and its register classes in `op/classes.rs`
- `src/egraph/` -- E-graph, union-find, rewrite rules, cost-based extraction
  - `rewrite.rs` -- `NodeRule` (one node in, the classes it equals out) and `on_create`, which runs every family on a node the moment `EGraph::add` makes its class
  - `build.rs` -- `rebuild_with_rules`: the pre-rule graph copied children first with rules on; post-order sweeps repeated until no node is added, so a cycle resolves through its acyclic way in
  - Rule families, one file each: `algebraic.rs`, `strength.rs` (multiplies), `divide.rs` (division and remainder by a constant), `distributive.rs`, `isel.rs`, `addr_mode.rs`, `known_bits.rs`, and `vector.rs` (lane algebra, a constant multiply as shifts and adds, and SSE2 selection); `cost.rs` and `extract.rs` price and pick; `dump.rs` is `BLITZ_DEBUG=egraph`
  - `rule_interactions.rs` -- tests of the families together, on graphs built with `EGraph::with_rules`
- `src/schedule/` -- `ScheduledInst`, an instruction with its registers named, and a block of them as linearization left it
- `src/compile/` -- End-to-end pipeline: barrier system, precoloring, lowering to x86
  - `mod.rs` -- `compile`, the phases in order, one call each. `module.rs` runs it over a module, after the passes that see every function (`run_module_passes`)
  - `options.rs` -- `CompileOptions` and `PASSES`, the table of `BLITZ_PASSES` names; `error.rs` -- `CompileError` and `DiagnosticSink`
  - `ir_passes.rs` -- The order of the IR passes, the rewrite, extraction, and `linearize_function`
  - `state.rs` -- `FnState`, the function between linearization and allocation; `LowerCtx`, the allocated function lowering reads
  - `order.rs` -- Each block's instruction order: `list_schedule` or, at `-O0`, barrier groups; then flags, and the operands of effectful ops
  - `list_schedule.rs` -- The order at `-O1`, decided from the block's last instruction backwards with loads, stores and calls as nodes, by how many registers are held, or the order the block came in where that keeps the multiplier busier
  - `allocate.rs` -- The split-and-recolour loop around the allocator, and the checks on what it returns
  - `blocks.rs` -- Lowers each block: entry parameter moves, runs of pure ops, effectful ops, the terminator
  - `body.rs` -- `Body`, the machine code of all blocks: jump cleanup, dead instructions, loop padding, encoding, and the `stats`, `waste`, `slots` and `asm` reports
  - `ir_print.rs` -- `--emit-ir`, the same phases up to the instruction order
  - `linearize.rs` -- Per-block `VRegInst` lists: where one e-class becomes several VRegs. Runs twice when `phi_removal` finds something
  - `phi_removal.rs` -- Trivial block parameters, removed on the CFG and paid for by re-linearizing. Verifies its own result and backs off
  - `availability.rs` -- Which forms of a value need something that appears later than the value, for extraction to refuse
  - `traps.rs` -- Which divisions may trap, and so may not be computed in front of a loop, above a branch or before a call
  - `sccp.rs` -- Block parameters the meet over all predecessors proves constant, removed rather than merged, before extraction
  - `dead_arms.rs` -- The arms a constant condition never takes, removed from a function right after calls were inlined in it, with `sccp.rs` in turn. The graph is copied without what only they computed. Part of inlining (`BLITZ_PASSES=-sccp` or `-inlining`)
  - `dce.rs` -- Dead Code Elimination (two-pass: unreachable blocks, constant branch folding, dead loads)
  - `latency.rs` -- Which innermost loops wait on a chain of results rather than on the ALUs, read off the schedules before the splitter; `emit/const_mul.rs` acts on it
  - `licm.rs` -- Loop-Invariant Code Motion (loop detection, preheader insertion, invariant hoisting)
  - `indvar.rs` -- Loop induction analysis: which header parameter the loop
    advances and by how much, which predecessor is outside it, what each
    parameter is on entry, an address as a linear form over the counter, and the
    range of each counter (`record_counter_ranges`, from the exit test --
    known bits alone cannot see it). Shared by `lsr`, `vectorize`
    and the index-range pass; reads `PureOp`s, since all run before the rewrite
  - `vectorize/` -- Counted loops a vector at a time (`mod.rs` the driver
    and the loop's shape; `splice.rs` the vector loop put in front of the scalar
    one; `repeat.rs` up to four copies of its body per test of the counter, in a loop of its own in front where the length is unknown, and the loads two copies share;
    `reduce.rs` reductions; `group.rs` records and their
    lane permutations; `translate.rs` a scalar value said over lanes;
    `widen.rs` a narrow store computed in lanes twice as wide and packed;
    `ymm.rs` a loop or a nest in front with two vectors to a 32-byte register, one per round;
    `halves.rs` 64-bit elements beside 32-bit lanes, a pair of vectors each;
    `flatten.rs` a body's `if`s said as `Select`s, which become masks, and a store in
    an arm as one every lane makes;
    `outer.rs` a loop holding one inner loop, its values uniform or varying
    across lanes; `ranges.rs` whether the bytes two accesses reach are apart, asked on entry): a loop whose body is a
    straight line, or branches around values and stores, storing `a[i] = f(...)` and reducing `p = p op g`,
    every value lane-wise in the store's width (counter, invariants,
    constants, loads; add, sub, mul, and/or/xor, shifts, truncation,
    extension, float add, sub, mul and div, 32-bit integers to floats, and a choice by a compare), with accesses grouped into records (fields of one stride,
    de-interleaved by even/odd lane picks) or gathered a lane at a time, becomes a
    `V128` loop **spliced in front of** the original, which is then the scalar
    tail -- why the tail is free, why a short trip count needs no case, and why
    there is no over-read. It builds `VecOp` nodes and leaves the instructions
    to the e-graph. Before LICM, so splats of invariants are hoisted
  - `dependence.rs` -- Memory dependences of a counted loop in iterations: for
    each pair of accesses (one a store), the distances at which they touch a
    common byte, from their `indvar::linear_form`s, else `AliasInfo`.
    `overlap_checks` is the vectorizer's whole legality rule: no access may
    see a later access's effect from an earlier iteration of the same window
  - `carry.rs` -- Loop-carried store-to-load forwarding: a load of what the previous iteration stored becomes a header parameter the store's value is passed into, whether the address moves with the loop or stays. The first value (`Seed`) is what the blocks in front of the loop have already, a load there, or a load behind a copy of the loop's test. After LICM, before LSR. On at -O1 (`BLITZ_PASSES=-carry`)
  - `split_rounds.rs` -- A loop whose choices by the counter change in its first or last round runs that round apart. Runs after the unroller
  - `load_hoist.rs` -- A load of one address that nothing in the loop writes, made once in front of the loop. Runs before the vectorizer and LICM
  - `entry_loads.rs` -- What `carry.rs` and `load_hoist.rs` share: whether a load can be made before a loop's first round (`Entry::seed`), and making it, behind a copy of the loop's test where the loop may not run
  - `lsr.rs` -- Loop strength reduction: an address recomputed from the induction variable becomes a pointer the loop carries. The step is a constant or a value the loop does not change (`lsr/step.rs`). Addresses a constant apart share one pointer, and an index left feeding only its exit test is replaced by a pointer compare against a preheader limit (linear function test replacement). In innermost loops a multiple of the counter, by a constant or such a value, that is a plain value becomes a running sum. On at -O1 (`BLITZ_PASSES=-lsr` turns it off) An address the encoding holds is carried too when that rids the loop of its counter. A loop that goes on where another stops starts from the pointers of that one (`start_from_pointers`). `lsr/exit_test.rs` moves the exit test onto a pointer, as a plan that changes nothing and a step that applies it
  - `accesses.rs` -- Pending memory accesses by base and offset, for forwarding and DSE
  - `alias.rs` -- Address classification (`AddrBase`), may-alias / must-alias
  - `forward.rs` -- Store-to-load and load-to-load forwarding, across blocks where every predecessor agrees. A load narrower than the store takes a piece of its value, and one of a stack slot is put together from several stores. Runs first and again after SCCP
  - `dse.rs` -- Dead store elimination: within a block, and stores to a private stack slot (`escape::private_slots`) that no load reads (`drop_unread_locals`)
  - `interp.rs` -- Runs a function's IR before and after every pass, for `BLITZ_VERIFY=run`
  - `branch_cond.rs` -- A branch on a condition read out as a value branches on the condition; the polarity rule is `egraph::algebraic::tested_condition`, shared with the rule that unwinds the same shape as a value
  - `branch_facts.rs` -- A value that a branch proves not negative is divided and widened unsigned below it. After the loop passes, which read an index as a sign extension. On at -O1 (`BLITZ_PASSES=-branch-facts`)
  - `exit_edges.rs` -- A constant a loop passes on its way out gets a block on that edge, so it is loaded once and not every round. After the loop passes and range checks, before block joining. On at -O1 (`BLITZ_PASSES=-exit-edges`)
  - `ranges.rs` -- What a value can be in one block: its arithmetic, the branches above it and what each way into a join passes. Read by `branch_facts.rs`; `range_check::bound` reads the branches
  - `range_check.rs` -- Two branches that hold a value between two constants become one unsigned compare. After the loop passes, which know a counter by the test against its bound. On at -O1 (`BLITZ_PASSES=-range-check`)
  - `specialize.rs` -- Loop specialization by state: a loop whose header parameter only ever holds constants gets one copy of its body per constant, so an arm jumps straight to the next state's code; what it refuses is its module doc. On at -O1 (`BLITZ_PASSES=-specialize`)
  - `ifconv.rs` -- If-conversion: a diamond or triangle whose arms only choose the join's arguments becomes one jump passing `Select`s, arms that each load a field of one object included; which arms qualify and why is its module doc
  - `store_join.rs` -- Stores to one address that end every way into a join become one at the join, of a parameter that carries the value, so the arms are left only a choice. On at -O1 (`BLITZ_PASSES=-store-join`)
  - `block_join.rs` -- A block that is the only way into the next becomes one block with it, so that ordering and register placement see both. Last of the CFG passes before the rewrite. On at -O1 (`BLITZ_PASSES=-block-join`)
  - `late_reads.rs` -- Who still needs a value's register without naming it: the reader of a truncation, and the arithmetic a load folds into. `list_schedule.rs` steps a loop's values after them
  - `mask_sink.rs` -- A running total masked every iteration is masked where it is read, and only as far as the reader needs its high bits: which parameters form one total (a web), who reads it whole, and the rebuild of every value over it. After if-conversion, before the vectorizer. On at -O1 (`BLITZ_PASSES=-mask-sink`)
  - `unroll.rs` -- A short loop with constant ends becomes one copy of its body per iteration: an innermost one where that leaves the loop around it flat, and one around a loop that steps by its counter or multiplies by it, so that each copy has a constant stride; the header stays and receives the final values. On at -O1 (`BLITZ_PASSES=-unroll`) After the vectorizer, `run_single_rounds` makes straight code of loops known to run once and removes those known not to run
  - `copy_loop.rs` -- What `specialize` and `unroll` share: a new name for everything a copied block defines, and operations rebuilt to read them
  - `reassociate.rs` -- A loop's integer sum, or product or bitwise chain, scalar or in lanes, takes the term that the previous round left last. Simulates the loop's rounds on the IR (`Timing`) to find the terms on its slowest chain, and keeps the new order where a round gets shorter. After `carry`, before LSR. On at -O1 (`BLITZ_PASSES=-reassociate`)
  - `xor_tables.rs` -- A chain of shifts, masks and xors over one value, such as a CRC's bit loop once unrolled, is read from one or two tables of 16 entries: the proof that every result bit is an xor of source bits (`Linear`), which chains are worth it, and the lookup that joins the value's class. On at -O1 (`BLITZ_PASSES=-xor-tables`)
  - `linear_loop.rs` -- A counted loop that only shifts and xors, over one value or several, is replaced by what it leaves: its parameters laid side by side in one word (`Packed`), the round as a map of that word's bits applied as often as the loop runs, and each result as a shift and at most two tables. For the loops `unroll.rs` leaves, which lie in no other. On at -O1 (`BLITZ_PASSES=-linear-loop`)
  - `closed_form.rs` -- A loop with no effects whose every parameter steps by something linear in its counters is replaced by a formula in the trip count; the header stays and receives the final values. On at -O1 (`BLITZ_PASSES=-closed-form`)
  - `cfg.rs` -- CFG helpers (block-id map, successors/predecessors, RPO, dominators, natural loops (`natural_loops`, the one definition LICM, loop depths and loop placement share), loop depths, loop headers, `block_layout_order`, which puts what `__builtin_expect` calls rare behind the rest), and `commit_terminator_arg_vregs`. Every derivation of the CFG's edges lives here. **RPO is the dominance order and is what everything before phase 7 reads; `block_layout_order` is emission order and is what phase 7 onward reads**. Two loop depths live here and they answer different questions: `block_loop_depths` is the dominator-tree count of loops containing a block, which the layout needs exact, and `spill_weight_depths` is the `func.blocks`-order estimate the spill costs are priced against
  - `pressure.rs` -- Register-pressure estimate before scheduling, shared by LICM and inlining to decide whether a transform fits
  - `flags_remat.rs` -- Re-emits a comparison wherever its flags would be read after something wrote EFLAGS; `BLITZ_VERIFY` checks the result
  - `barrier.rs` -- Barrier groups, `populate_effectful_operands` (call/load/store arg liveness)
  - `program_point.rs` -- `ProgramPoint` type for range-keyed class/vreg lookups
  - `split/` -- Pressure-driven live-range splitting. `mod.rs`: `SplitRequest`, `plan_splits` and which points of a block to relieve; `liveness.rs`: live sets and pressure; `victims.rs`: which values leave one overfull point, and how; `uses.rs`: how often each value is read, and so what moving it costs; `params.rs`: block parameters that live in a slot, one method per rule; `plan.rs`: `PlanBuilder`, the one place that makes stores and reloads, and `apply_plan_to`; `format.rs`: the `split` trace
  - `canon.rs` -- Canonicalize CFG `ClassId`s after each e-class merging pass
  - `precolor.rs` -- ABI register constraints for calls
  - `terminator.rs` -- Lowers returns, jumps and branches, and picks which side of a branch falls through
  - `call_args.rs` -- Gives stack arguments that some call also wants in a register a name of their own, where a call has more of them than there are registers
  - `slot_args.rs` -- The stores that fill the slots of block parameters living in the frame: in the predecessor's block, on the edge alone where the other way out still reads the slot, or parked in a slot of their own when the registers do not hold them
  - `slot_sharing.rs` -- After allocation: spill slots that are never needed at once become one, the ends of a copy first, and the copies go (`BLITZ_PASSES=-slot-sharing`)
  - `edge_copies.rs` -- What each block parameter needs from the edge into it (a register copy, a slot store, nothing), and the order of the copies
  - `jumps.rs` -- After layout: jumps threaded through empty blocks, returns duplicated over jumps to them, jumps to the next instruction removed
  - `target.rs` -- Tells a function's graph what the processor has (`x86/features.rs`) and writes out as arithmetic what it has no instruction for. Module-level, first
  - `sincos.rs` -- `sin` and `cos` of one angle in one block become one call of `sincos`. Module-level, after inlining. On at -O1 (`BLITZ_PASSES=-sincos`)
  - `memory_calls.rs` -- `memcpy`, `memmove` and `memset` of up to 64 bytes become loads and stores, `strlen` of a constant its length. Module-level, before inlining and after it. On at -O1 (`BLITZ_PASSES=-memory-calls`)
  - `tail_loop.rs` -- A self tail call becomes a jump to the top of the body, whose first block takes the parameters. Module-level, before inlining. On at -O1 (`BLITZ_PASSES=-tail-loop`)
  - `tail_cycle.rs` -- Functions that call each other in tail position: one takes in the bodies of the rest, and `tail_loop.rs` makes the calls to itself that are left a loop. Module-level, before inlining. On at -O1 (`BLITZ_PASSES=-tail-cycle`)
  - `escape.rs` -- Which stack slots other code can reach, each judged on its own. Asked by the tail-call passes and by the vectorizer before it adds a store
  - `tail_call.rs` -- Which calls leave the function by a jump, decided before the frame layout so that a function with no other call needs no stack alignment; a pointer to a local that escapes keeps every call a call
  - `rotate.rs` -- Loop rotation: the header's test copied onto the back edge,
    on the emitted item lists after allocation, so nothing in the e-graph or the
    block parameters moves
  - `lower/` -- Pure ops to machine instructions. `mod.rs`: a run of a block, its markers, spill moves and divisions; `op.rs`: `PlacedOp`, one op given its registers, by family; `memory.rs`: typed loads and stores, and frame slots
- `src/regalloc/` -- Register allocator
  - `mod.rs` -- What both allocators take and return (`AllocRequest`, `Allocation`)
  - `global_allocator/` -- The -O1 allocator: function-scope Chaitin-Briggs colouring with a spill loop. `mod.rs`: `allocate_global`, which takes merges back when a colouring blames them, and `Attempt`, the round loop; `graph.rs`: the interference graph and the clobber phantoms; `pins.rs`: values the ABI wants in one register; `copies.rs`: the copies two-address instructions would need; `colour.rs`: colouring and what did not fit; `spill_choice.rs`: what a round spills; `report.rs`: failure messages and traces
  - `fast.rs` -- The -O0 allocator: every value in a frame slot, registers borrowed one instruction at a time. No liveness, no interference graph, no coalescing, no splitting. Two independent implementations are what make an allocation bug a disagreement `run_diff.sh` can see rather than an answer both levels give
  - `spill.rs` -- Spill/reload insertion, rematerialization, `collect_call_arg_vregs`
  - `slots.rs` -- `SlotAllocator`: one frame-slot numbering per function, each slot recording the pass that owns it
  - `coalesce.rs` -- Optimistic copy coalescing, and `CoalesceAliases`, what each merged VReg is called afterwards
  - `liveness.rs` -- Backward dataflow liveness
  - `interference.rs` -- Interference graph construction
  - `coloring.rs` -- Graph coloring
  - `global_liveness.rs` -- Cross-block liveness for multi-block functions
- `src/x86/` -- x86-64 encoding: registers, ABI, addressing modes, instruction encoding
- `src/inline/` -- Function inlining pass
  - `direct.rs` -- A call of a value that is known to be a function's address is made a call of that function first
- `src/emit/` -- Machine-level passes and ELF emission
  - `peephole.rs` -- Per-block peephole over the lowered instructions
  - `const_mul.rs` -- `imul` by a constant as `lea`, or as `mov; shl; sub` in a latency-bound loop (`BLITZ_PASSES=-const-mul`)
  - `dead_inst.rs` -- Register writes nothing reads, left behind by address folding, and zero extensions of what is already zero-extended
  - `copies.rs` -- A copy is not made where all that reads it can read the register it copies, zero extensions of a clear upper half included
  - `slot_registers.rs` -- A spilled value is read from a register that is free where it is needed, once the code is final; loads it once in front of a loop and on the ways into a join that lack it, and drops stores nothing reads. On at -O1 (`BLITZ_PASSES=-slot-registers`)
  - `mem_fold.rs` -- A load, one operation and a store back to the same address become one instruction, as do a load moved on into a vector register and a constant with its store (`BLITZ_PASSES=-mem-fold`)
  - `align.rs` -- Loop placement: `LoopSpan` (a loop as the stream holds it) and the pad rule, header alignment plus branches per op-cache line
  - `relax.rs` -- Branch relaxation (rel8 vs rel32)
  - `waste.rs` -- Finds instructions a better choice earlier would have left out; changes nothing. `BLITZ_DEBUG=waste` prints them, `run_codesize.sh` holds their count
  - `phi_elim.rs` -- One step of a sequentialized parallel copy
  - `lines.rs` -- Source lines: the DWARF line table
  - `debug_info.rs` -- The DWARF entries for the file, its types, global variables and functions, with their scopes, inlined calls and variables
  - `unwind.rs` -- Unwind tables: follows RSP through the encoded instructions, and writes `.eh_frame`
  - `placement.rs` -- Which section each function and global goes to and where in it, for the object, unwind and debug writers
  - `object.rs`, `elf.rs` -- Object building and ELF writing
  - `jit.rs` -- Loads an object into the running process: memory, relocations, jumps to what is far away
- `src/trace.rs` -- Debug tracing (`BLITZ_DEBUG=sched,liveness,regalloc,asm`, `BLITZ_DEBUG_FN=funcname`); `BLITZ_FORCE` (extraction takes these nodes) and `BLITZ_ORDER` (perturb the list scheduler) for experiments; `TRANSFORMS` and `fired`, the counts behind the fuzz coverage table
- `src/stress.rs` -- `BLITZ_STRESS=<seed>[:regs,order,forms,passes]`: the compiler's free choices varied by a seed, for `tests/hunt.sh`
- `src/disasm.rs` -- Disassembly through `objdump`, for traces, `tinyc --emit-asm` and tests
- `src/verify.rs` -- IR and machine-level verification (`BLITZ_VERIFY`); see Verification below
- `crates/tinyc/` -- Tiny C frontend (subset of C -> Blitz IR). `parser/` keeps the scopes, since what a name means decides how C parses, and `typing.rs` gives an expression's type without compiling it, for `sizeof`. `layout.rs` places the members of structs and unions, `constant.rs` evaluates constant expressions and `initializer.rs` says which value of an initializer goes where, which `codegen/initialize.rs` stores or puts in a global. `codegen/convention.rs` says how each convention passes and returns a type, structs among them, and `codegen/variadic.rs` finds the arguments behind `...`. `codegen/switch.rs` has `switch`, labels and `goto`. `codegen/int128.rs` computes `__int128` in two registers, and `codegen/builtins.rs` has the bit, overflow and stack built-ins. `codegen/instructions.rs` has the functions that are one instruction, `asm.rs` has the constraints and operands of `asm` statements, `assembler.rs` runs `as` on the text
- `crates/blitztest/` -- FileCheck-style test tool
- `tests/fuzz/` -- `gen_c.py` (UB-free random program generator), `gen_state.py` (loops driven by a
  state variable), `gen_index.py` (array loops with subscripts with and against
  the counter, recurrences and two-level nests), `gen_mask.py` (masked running totals), `gen_tail.py` (functions
  calling themselves or each other in tail position), `gen_sum.py` (loops that only count and sum), `gen_cond.py`
  (totals and stored values chosen by `if`s, and stores in their arms), `gen_pick.py` (walks over
  linked structs whose `if`s choose which field to read), `gen_float.py` (loops over floats, with
  NaNs and zeros of both signs), `gen_bits.py` (loops that shift and xor a bit at a time), `gen_divide.py` (divisions by constants), `gen_guard.py` (divisions by variables that a branch or a call keeps from trapping), `gen_chain.py` (totals that are sums of several terms), `gen_jump.py` (`switch`, `goto` and initializers), `gen_fields.py` (structs with bit-fields, judged by cc alone), `gen_pun.py` (unions of floats and integers, written through one member and read through another, judged by cc alone), `gen_carried.py` (loops that carry more values than there are registers), `gen_exact.py` (128-bit integers, overflow and bit built-ins, arrays of variable length, `goto *`), `oracles.sh` (the
  three-oracle check of one program), `run_fuzz.sh` (generated programs) and
  `run_corpus.sh` (the saved ones in `corpus/`)

## Tests and tools

| Path | What |
|---|---|
| `tests/gates.sh` | Every gate in one command, `--full` adds fuzz |
| `tests/compare_perf.sh` | Cycles of two compilers, interleaved rounds, min per kernel |
| `tests/placement.py` | Cycles of one program by two compilers at every third address of a cache line, which tells a slower one from an unlucky layout |
| `tests/lib.sh` | What the shell harnesses share: finding the binaries, one job per file with verdicts in order, the generator of each program shape |
| `tests/cycles.py` | The timer under the harnesses: quiet core, disturbed runs repeated, hung programs stopped |
| `tests/function_gaps.py` | The functions of the outside programs that lose most to gcc's, and with `--swap` what a program gains with gcc's version of one |
| `tests/explore_forms.py` | What better instruction forms and orders would be worth, per kernel |
| `tests/run_perf.sh` | Cycles against `gcc -O2` and `clang -O2` over `live` |
| `tests/run_lines.sh` | Runs programs in gdb (`lines_hit.py`) and checks that the source lines blitz says ran, and the inlined calls gdb shows there, are among those of the C compiler's build, and that `-g` leaves the `-O1` code alone |
| `tests/run_memory.sh` | Runs every lit program from memory (`tinyc -run`) and linked, and compares |
| `tests/run_library.sh` | Builds `tests/library/library.c` as a shared library and `program.c` against it, each by cc and by tinyc, and runs every mix |
| `tests/run_abi.sh` | Links callers and callees from `gen_abi.py`, one side by cc and one by tinyc, SysV and `ms_abi`, with `tests/abi/probe.S` in between, which checks the registers a call has to preserve and overwrites the rest |
| `tests/run_outside.sh` | Compiles programs that are not ours, by the drivers and small C headers of `tests/outside/`, and checks that they print what the C compiler's build prints. `--fetch` gets the sources, at the commits `tests/outside/sources` names |
| `tests/run_outside_perf.sh` | Ranks 18 of those programs in cycles against gcc and clang: `build`, then `time` |
| `tests/run_kernel.sh` | Boots `tests/kernel/kernel.c` in QEMU, where a page fault is mended and timer interrupts land in functions with small frames, and checks that it breaks when `-mno-red-zone` or `-mno-sse` is left out |
| `tests/run_variables.sh` | Runs programs in gdb (`variables_seen.py`) and checks that the variables gdb shows for the `-O0 -g` build have the names, types and values that the C compiler's build gives them at the same line |
| `tests/run_unwind.sh` | Steps through programs in gdb (`unwind_step.py`) and checks what the unwind tables say at each instruction |
| `tests/run_codesize.sh` | Instructions, bytes, spills, reloads, copies, waste against `tests/baselines/` |
| `tests/run_scaling.sh` | Whether compile time grows in step with the number of loops or branches in a function, with the length of a block and with the number of calls |
| `tests/explore_scaling.py` | Which kinds of program take more than their share of compile time as they grow: some two dozen shapes, each at three sizes. `--check` is part of `run_scaling.sh` |
| `tests/run_identity.sh` | Whether two compilers emit identical code |
| `tests/loop_census.py` | What the innermost loops spend instructions on: spills, copies, index arithmetic |
| `tests/profile.sh` | Where compile time goes |
| `tests/codegen_checks.rs` | Builder-level codegen tests with FileCheck patterns |
| `tests/lit/` | Lit tests; `bench/` and `live/` are the perf kernels |
| `tests/lit/run_tests.sh`, `run_diff.sh` | Lit runner; `-O0` vs `-O1` vs `cc` differential |
| `tests/fuzz/gen_c.py`, `gen_abi.py`, `gen_state.py`, `gen_index.py`, `gen_mask.py`, `gen_tail.py`, `gen_sum.py`, `gen_cond.py`, `gen_pick.py`, `gen_float.py`, `gen_bits.py`, `gen_divide.py`, `gen_guard.py`, `gen_chain.py`, `gen_jump.py`, `gen_pun.py`, `gen_fields.py`, `gen_carried.py`, `gen_exact.py` | UB-free program generators that predict their own output, but for `gen_fields.py` (`gen_main.py` is the command line of all but the first two) |
| `tests/hunt.sh` | A search for wrong code over seeds nothing has run, in rounds of C programs, interpreted passes, random IR and byte functions, until something is found or the time is up. Run on request, never by a gate |
| `tests/fuzz/swarm.py` | The generators' random source; with `SWARM=1` each program leans its own way at every choice |
| `tests/mutants.py` | Switches the passes' conditions off one at a time, in an instrumented copy, and lists those no program misses. Run on request, under a memory cap |
| `crates/blitztest/src/bin/irfuzz.rs` | Random IR compiled under `BLITZ_VERIFY=run`, reduced to the steps that fail. `bytes` also runs the machine code on every pair of bytes |
| `tests/fuzz/run_fuzz.sh`, `run_corpus.sh`, `oracles.sh` | Generated sweep with its transform coverage table, saved corpus, the three-oracle check |
| `tests/fuzz/corpus/` | Programs blitz once got wrong: `fixed/` must pass, `open/` is expected to fail |
| `tests/fuzz/triage.py` | From a failing program to a reduced one, the pass behind it and how the code differs |
| `tests/fuzz/reduce.py`, `perturb.py`, `read_frame.py`, `read_double_sum.py` | Reducing and localizing a wrong answer |
| `tests/fuzz/compare_ref.sh` | Generated programs before and after, per (program, level) |
| `tests/fuzz/count_trivial_phis.py` | Counts trivial block parameters in emitted code |

## Docs

- `README.md`: what blitz is, building, the test harnesses.
- `docs/WORKING-NOTES.md`: the roadmap and the one plan: where it stands, what is next, how to work.
- `docs/DECISIONS.md`: goal, non-goals, known bugs, what is settled and what would reopen it.
- `docs/MEASURED.md`: everything tried and closed, with its numbers, indexed by topic.
- `docs/REGALLOC.md`: linearization, splitting and allocation: the rules, and what lost.
- `docs/EGRAPH.md`: how the e-graph is built, rewritten and extracted.
- `docs/DEBUGGING.md`: how miscompiles get found here.
- `docs/ir.md`: the IR, with worked examples.
- `examples/`: one runnable program per topic. `tests/examples.rs` runs them all.
