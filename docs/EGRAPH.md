# The e-graph

The e-graph holds a function's pure values: arithmetic, constants, comparisons,
addresses. Effectful ops (loads, stores, calls, branches) stay in the CFG and
name pure values by `ClassId`. Its job is instruction selection plus a cleanup
rewriter: every machine form a value could take lives in its class, and
extraction picks one by cost.

## Data

- `EGraph` (`egraph/egraph.rs`): a union-find over classes and a hash-cons memo,
  so a node with canonical children exists once.
- Each class carries three analyses: `constant_value`, `known_bits` and `upper_bound`. A merge
  asserts the two classes are one value, so it unions their facts; two
  different constants, or contradictory known bits, are a `debug_assert`.
- **A constant has one spelling**: an `Iconst` holds its value sign-extended
  from its type's width, asserted in `EGraph::add`.

## How the graph is rewritten

The graph is built raw by the frontend, and every CFG and loop pass from
forwarding to the index-range proof reads that raw form first, because they match
generic ops (`docs/LAYOUT.md` has the order).

The rewrite is a rebuild (`egraph/build.rs`, `rebuild_with_rules`): the graph is
copied children first into a fresh one with rules switched on, so every node is
rewritten once, at the moment `EGraph::add` creates its class, with its children
already final. Post-order sweeps repeat until none adds a node, which is how a
cycle through a block parameter resolves through its acyclic way in.

`rewrite::on_create` runs on each new class:

1. `known_bits::transfer` computes the node's known bits and `known_bits::bound`
   its largest value.
2. Every `NodeRule` family in order -- algebraic, strength, divide, distributive, isel,
   addressing, known bits -- each taking one node and returning the classes it
   equals, merged older first.
3. A class that has become a constant stops there.
4. Past `MAX_DEPTH` nested rewrites only isel runs, since instruction selection
   is a correctness step: extraction fails on a class with no machine form.

There is no saturation loop. Iterating to a fixpoint was worth 0.39% of cycles
and cost compile time; it is in `docs/MEASURED.md`.

**The union-find is still needed.** `on_create` merges a node's class with what
its rules prove equal, and four CFG-side passes merge existing classes: store
forwarding, SCCP, trivial block-parameter removal and the inliner. After each,
`compile/canon.rs` re-canonicalizes the class ids the CFG holds, which
`BLITZ_VERIFY=strict` checks.

**Two comparisons are one class only when every flag agrees.** `a - b` and `0` compare
equal exactly when `a` and `b` do, but the two set different sign and overflow flags once
the difference wraps, and a class of flags is read under any condition. So an equality that
holds for one condition is stated on the `Select` that asks it (`select_of_zero_test`), or
on the branch (`compile::branch_cond`), never between the `Icmp`s.

`BLITZ_VERIFY=run` runs a function on real inputs and requires every node of a class to give
the same value, which is the check for a new rule. `irfuzz bytes` does it over every pair of
bytes; a rule needs the generator to build the shape it matches, and
`BLITZ_DEBUG=merges` says whether it did.

## Extraction

`egraph/extract.rs`, bottom-up dynamic programming over the reachable classes.

- A generic `PureOp` with no x86-64 encoding costs `INFINITY`, so only machine
  forms are extracted.
- A form is refused where the class has one that can be computed earlier (`compile/availability.rs`).
  Equal does not mean available: `(a + j) - (b + j)` is `a - b`, and exists only inside the loop
  that counts `j`. Cost does not settle this, since a loop's counter costs nothing.
- A constant costs nothing itself. A machine op that reads a constant child from
  a register is charged `CostModel::const_materialization` for the `mov` that
  fills it; an immediate rides on the op (`X86AddI`, `X86CmpI`, `X86Lea4`).
  Charging that `mov` once per shared constant instead was tried and loses.
- `x & y` compared with zero is `X86Test(x, y)`, which needs no `and`. Where the value of `x & y` is used as well,
  `ExtractionResult::compare_masks_in_use` takes the compare of it back, since only the finished choices say what else
  is computed. The peephole then drops that compare behind the `and`, whose flags are the same.
- `extract_at` answers the splitter's question: the cheapest form of a class
  given what is live at one point, for rematerialization.

After extraction, linearization turns classes into per-block VRegs
(`compile/linearize.rs`); a load or store address the block computes itself is
committed folded into the access rather than given a register.

## Not done yet

Extraction prices nodes one at a time. It cannot see register pressure (a shared
value costs the same whether it is live for one instruction or across a loop) or
the critical path (a cycle saved on a loop's longest chain counts like any other).
An exhaustive search over forms and orders put what choosing better could give at
about 2% over the `live` kernels. The one large case, a multiply on a loop's
recurrence, is decided after allocation instead (`emit/const_mul.rs`): the short form
reads its operand twice, and in the e-graph that costs a register.

## Debugging

`BLITZ_DEBUG=egraph` dumps the graph before and after the rewrite, each node with
its own cost and the node extraction chose. `BLITZ_DEBUG=merges` names the rule
behind every union.

## A class of flags does not say which condition is asked

`a < b` and `a == b` set the same flags, so their comparisons share one class. The condition
is on the reader: `Select(cc)`, or the branch. A rule that takes it from an `Icmp` node in the
flags class gets whichever comparison was built first. That gave `-(a == b)` the value of
`-(a < b)`, at both levels, and only the check that all forms of a class are equal
(`BLITZ_VERIFY=run`) could see it.

## Source lines

A class carries the line that was being built when its first node was made (`EClass::line`), and
`rebuild_with_rules` gives what the rules add the line of the class they rewrite. Constants and
parameters have none, since they belong to no use more than to another, and neither has a
computation that turns out equal to one: a debugger would stop at its line wherever the constant
is used. Two lines that compute the same value share one instruction, which has the line of the
first.

The schedule computes values ahead of earlier statements' stores, and a debugger that stopped
there would show variables that are not set yet. `emit::lines::places` finds that code, and its
rows are not statements (`is_stmt`, DWARF 5, section 6.2.2): it has its line and is no place to
stop at.

A `Line` also names the scope it is in, a block with variables or an inlined call
(`FunctionSource::scopes`), and each scope names the one around it. `inline::remap` renames them
when a callee is copied in.
