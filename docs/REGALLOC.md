# The back end: linearization, splitting, allocation

How values get registers, the rules that keep it correct, and what was tried and
lost. Read it before changing the allocator, the splitter, coalescing or the
block-parameter machinery: nearly every wrong-code bug in blitz came from here.
The step-by-step history is in git.

## The root cause to keep in mind

**One e-class is one expression, not one value.** After extraction every
consumer needs to know which register holds a value in this block at this point,
and an e-class has no position. One class maps to several VRegs: it is emitted
again in each block its emitter does not dominate, the splitter adds a VReg per
reload, and coalescing renames some. Two predecessors that compute the same
expression each put it in a register of their own, and two blocks' parameters
can share a class and hold different values.

So the CFG states registers, and nothing downstream reconstructs them:

- **`EffOperand`** (`Load.addr`/`.result`, `Store.addr`/`.val`, `Call.args`/
  `.results`, `Branch.cond`, `Ret.val`) and **`TermArgs`** (block arguments) hold
  classes while the IR is being transformed and are committed once, at the end of
  linearization, by the `cfg::commit_*` functions. Committed, each carries the
  VReg *and* the class. The class still answers expression questions: whether an
  argument *is* the parameter it feeds, and whether a return is a constant.
- **`BasicBlock::param_vregs`** states each parameter's VReg. It is exact through
  the splitter and stale after coalescing.
- **`TermArgs::Committed` is not maintained past the splitter**, since routing takes
  an argument out of the register file. `Op::TerminatorArgs` is the carrier from
  there on: its operands are tagged with argument indices, so one can be missing.
- **Operands of a call, load or store ride on its barrier instruction**
  (`CallResult`, `LoadResult`, `SyncResult`, `StoreBarrier`, `SyncBarrier`,
  `VoidCallBarrier`), so liveness and
  the splitter's rewriting see them.
- **A foldable address is committed folded** (`EffOperand::Folded`): the barrier
  names its base and index, and `barrier::address_role_count` says how many roles
  come before a store's value. Without an index it is folded in every block, else
  only in the one that computes it (`linearize::fold_addresses`).

`cfg::resolve_block_param_vreg` is the only place that asks which VReg a
parameter is. It tries the target block's `Op::BlockParam` (122223 of 123595
resolutions measured), then the class map, where a reload covers block entry (442
of the rest), then `param_vregs`. A second derivation of that answer has caused
three bugs.

The class map (`ClassVRegMap`) still exists and cannot go: the splitter owns it,
its segments are per-point facts about reloads, and they nest, so `lookup` takes the
narrowest cover. **Resolving a per-block question through the function-wide map, or
through a snapshot from before the splitter, is a bug.**

## The passes

1. **Linearization** (`linearize.rs`) turns classes into per-block VRegs.
2. **`phi_removal`** drops parameters whose predecessors all pass one VReg, and
   those whose class is cheaper to recompute than to copy, then linearizes *again*:
   the target block has to re-emit the class, so patching in place is unsound. The
   merge it makes is not local, so it checks its own result (no block emits more
   barrier results than its effectful ops produce) and restores the CFG otherwise.
3. **Scheduling**, then `flags_remat`.
4. **The splitter** (`split/`, `-O1`), only where a trial colouring fails: spills
   or rematerializes by pressure and routes block parameters to slots. A round relieves
   every point with more values *live* than registers, since no colouring exists while there
   is one, and the trial is skipped. A point overfull only with its instruction's result may
   still fit, so those are taken a few a round (`points_in_round`).
5. **Colouring** (`allocate_global`, `-O1`): Chaitin-Briggs with optimistic
   coalescing and a function-wide spill loop, one slot per spilled VReg. A round
   takes values live across the points that did not fit, never a reload, and where
   there are none the value without a colour itself, block parameters included. The
   loop stops when a round raises the overshoot or has nothing to take.
6. **`regalloc::fast`** (`-O0`): every value in a slot, registers borrowed one
   instruction at a time. No liveness, colouring or splitting, on purpose: it is
   the second opinion `run_diff.sh` compares against.
7. **`compile/blocks.rs`, `terminator.rs` and `edge_copies.rs`** lower, and build the phi copies. They resolve nothing.

### Slot routing

A spill cannot relieve a value that is live *because the instruction there reads
it*. A terminator passing 28 arguments needs them out of the register file, and
only routing does that. An XMM parameter that is live past a call is routed first, since a
call takes every XMM register; one the call reads last stays where it is. Then there are three
triggers:

1. a block's parameters of one class outnumber the budget;
2. an edge's distinct arguments of one class outnumber it;
3. pressure at a point exceeds it, and the excess is more than half of what the
   spill loop could take there. That factor is a dial: 1 left programs that did not
   compile, 2 compiles all of them and costs size on register-starved ones.

A parameter that leaves the register file across the function (`split_across_blocks`) is routed as well, never stored behind its
marker. And one that is only passed on to a routed parameter takes the same slot (`route_feeders`), as long as its block does not
read the old value.

What has to hold, each from a miscompile:

- Every use of a routed VReg sits where the edge's stores have run.
- The store reads a value defined in the source block or live into it.
- The store comes after the argument's last use **and** after the block's last reload
  of the same slot, or the reload reads the next iteration's value.
- The store is skipped only when the argument *is* the parameter **and** the edge is
  a back edge. Equal VRegs or equal classes are not that question.
- Trigger 3 refuses a parameter group spanning two blocks: one class, two values.
- The store stays on its own edge where another way out of the block reads the slot as it
  is, or writes it: code after a loop computes from the last round's parameter, and a
  second way back can leave the parameter alone. `slot_args::SlotLiveness` answers that.
  Where the registers do not hold all such arguments, the excess is parked in slots of
  its own and copied on the edge.

## Slots in common

The splitter and the allocator mint a slot per spilled value and per routed parameter.
`compile::slot_sharing` then runs once on the allocated function. It is colouring with slots for
registers: a store is apart from every slot that is read later, except those that hold the stored
value. What has to hold:

- **The copies on one edge happen at once.** Each is apart from every other destination on the
  edge and from every slot the others read, even where one value is in both.
- **A slot in `Allocation::assignment` is pinned.** An instruction reads it as an operand, which
  `Op::spill_slot` does not show.
- **Slots share with slots of their width**, since `SlotAllocator` records one width per index.
- **Nothing moves in a function that a call returns to twice.**

## Registers that are left over

The splitter spills by the pressure it estimates, and reloads at every use, since a longer range could fail to colour. So the
final code has registers that are free where a slot is read again. `emit::slot_registers` hands them out on machine code,
where nothing can fail any more: for each slot it finds the registers that hold its value at each load, on every way there,
and takes the one that spares the most. What has to hold:

- **A register is taken only where it is dead.** What it held is then written before it is read on every way on, and that
  write ends the claim. A claim that is used makes the register live for the slots after it.
- **Every store is still made**, until no load of the slot is left behind it. So memory is right for the loads that stay.
- **A slot is touched only by whole moves of one kind.** Any other access to its cells, or one made while arguments are being
  pushed, leaves it alone.
- **Where ways meet, those that lack the slot load it**, where a third of what comes in, by weight, brings it in a register. In front
  of a loop one load is always worth asking about.
- **A copy of what was stored goes in front of a load on the way out**, which may write the register the copy reads.
- **Nothing moves in a function that a call returns to twice.**
- **A rotated loop's header is outside its loop**: it runs once, as the guard. Counted as inside, a load there looks as
  dear as the one it spares, and no loop gets one.

## Rules

- **A marker's position is not its value's position.** `Op::BlockParam` and
  `Op::Param` (`Op::is_param_marker`) can sit anywhere the dependence order
  allows, and the parameter is in its register from block entry. It interferes
  with everything named before its marker, and from there on with what its liveness
  says. Holding it to the last marker instead made a clique of six register
  parameters and every load of a stack parameter behind them.
- **The two local liveness scans must differ.** `split::compute_local_liveness`
  counts parameters as live over the marker run and `regalloc::liveness` does not.
  Unifying them forced real spills and cost programs their compile.
- **Call arguments are never rematerialized** by the spill pass: that would shorten
  the range past the call's clobbers.
- **A division's pair and an ALU op's pair** name fixed or shared registers. Nothing
  may be placed between the producer and its projections.
- **One `SlotAllocator` per function**, recording each slot's owner and width. A
  `V128` is two cells, and everything that touches it sizes itself from
  `SlotAllocator::bytes`. A spill op naming an unallocated slot is a
  `debug_assert`, since nothing later could see it.
- **Every reload and remat VReg carries the spilled value's type**
  (`regalloc::carry_vreg_type`). A missing type falls back to 64 bits, which once made
  `14 < -2` true.
- **R11 is the lowering scratch** and must stay out of allocation. So must any other
  register a lowering path names.
- **What `regalloc::fast` keeps out of slots**: EFLAGS; pair VRegs, whose halves get
  a slot each; jump arguments, which the phi copies read from their slots; and ABI
  registers, which matter at the call only.
- **The call-crossing budget is what the allocator has.** When colouring fails, the
  splitter retries with one register held back there, and then with one less
  everywhere, up to three times.

## Closed, with the numbers

Do not repeat these without a reason the old measurement no longer applies.

| tried | result |
| --- | --- |
| Victim by length over uses (the Chaitin ratio) for the splitter | three times a loss: 35 codesize regressions against 12, 88 more on `fuzz`. Prefer something that is neither length nor length over uses |
| Better colouring orders (reverse MCS, descending degree, full simplify/select) for a one-register overshoot | all need the same 15 colours; the choice of victim decides, not the order |
| Blocking a victim already split in an earlier round | worse: later rounds spill a different part of its range |
| Every parameter position gets its own VReg | `args` 15 to 11 of 15 programs compiling, `mixed` 15 to 10 |
| Removing parameters whose source is a load or call result, where it dominates | loses a program, gains none: the *value* is live at the edge either way |
| Skipping the splitter for single-block functions | 159 of 474 lit tests fail |
| Pinning every call result to RAX | two results with overlapping ranges collide; copy it out instead |
| Pinning a dividend to RAX | two live quotients took RAX and one destroyed the other |
| Excluding slot-spilled VRegs from coalescing | reverted twice; conservative, then optimistic coalescing helped |
| Class-level trivial-phi removal, before extraction | reads a register only one path wrote; the dominance condition that fixes it wins nothing |
| A verifier for two values stored in one slot | sound and vacuous: slots are allocated per victim |

`docs/MEASURED.md` has the later ones: Belady's rule, reload reuse, LICM's pressure
estimate, class placement, slot-routing rank, early-barrier spills.

## What the checks do not cover

- **An illegal coalesce.** `verify_register_sharing` canonicalizes through the
  coalescing aliases first, so two values merged wrongly are one VReg to it.
  Closing that means checking each merge against liveness measured on the schedules
  as emitted. Three wrong-code bugs landed there.
- **A register holding the wrong value.** It was written, so def-before-use holds.
  Only the differential and generated-program oracles see it.
