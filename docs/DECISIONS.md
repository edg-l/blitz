# Goal, limits and settled decisions

What blitz is for, what it will not do, and the choices that are made. The
roadmap is in `docs/WORKING-NOTES.md`.

## Goal

The best x86-64 code possible, from a compiler that targets nothing else. One target
lets the optimizer reason about addressing modes, flags, `lea`, two-operand
forms and one CPU's behaviour, where a portable backend has to generalize them away.

**The e-graph is where that should pay.** It holds every equal form of a value, x86
instructions included, and extraction chooses. An idea that can be said as "these are
equal, let cost decide" goes there first. Textbook passes are welcome beside it: they
remove the flaws that hide whether a new idea works, and they create forms to
choose from. Whichever measures faster stays.

**Cycles rank.** The measure is `bash tests/run_perf.sh`: cycles against `gcc -O2`
and `clang -O2` over the `live` kernels, which seed their data from `argc` so no
compiler can fold them (`bench`'s kernels can be folded and are not ranked).
Instruction counts invert on latency trades and ignore how often code runs; IPC rises
when a compiler emits more, cheaper instructions; wall clock varies by up to 45%.
All three only explain a result.

**Correctness is a precondition.** An optimizer this aggressive has bugs left, and
generated programs find them, so the generators have to stay ahead of the compiler.
Priors on where: register allocation by a wide margin, then the memory passes, then
operand widths. A second, simpler implementation of a pass finds the most: `-O0` has
its own allocator, scheduler and extractor so that `run_diff.sh` sees a bug in either.

## Not doing

- **Other targets.**
- **tinyc as a product.** It feeds the backend. A C feature is added when it blocks a
  codegen experiment. Not planned: preprocessor, typedef, enum, union, initializer
  lists, function pointers, bitfields, good diagnostics.
- **Toolchain completeness, for now**: PIC/PIE, TLS, sanitizers, LTO, PGO. Debug
  info, inline asm and the rest of what a kernel needs are on the roadmap.

DWARF constrains one thing today: `-O0` stays the level that
maps to source, so a pass that deletes a value someone could inspect is `-O1` only.
Removing an unreachable block is canonicalization and runs at both.

## Known bugs

None open. `tests/fuzz/corpus/open/` holds any there are. A green sweep is evidence
about the shapes the generators make: 682 of 1000 array-loop programs failed the
first time a generator built any, with every gate green.

## Settled by a fact

These do not expire.

- **Reusing a `sub`'s flags for a signed comparison with zero is unsound** across
  overflow. Eq/Ne and unsigned only.
- **Signed-ordering rewrites wait for `nsw`/`nuw`.** Guards:
  `an_ordering_against_zero_is_left_alone` in `egraph::algebraic`.
- **There is no flag-only ADD.** `Icmp(Eq/Ne, Add(a, k), 0)` becomes a compare with `-k`.
- **No `ror` or `shrd` form.** They compute what `rol` and `shld` compute at the
  same price, and extraction could not choose.
- **`must_alias` is e-class equality.** "Same base" reasoning belongs in `may_alias`.
- **Extraction ignores shared substructure.** Paying once for a shared node is NP-hard
  (weighted set cover), and Cranelift made the same call.
- **A load of a struct's field promises the whole struct can be read** (`Within`). C says so: `p->x`
  needs a whole object at `p`, and gcc relies on it the same way. Code that allocates less than its
  struct type and reads only the front of it is outside the promise. A plain `load` promises nothing.
- **AL is set on every call**, by `mov` and not `xor`: a variadic callee reads it, blitz
  cannot tell which callees are variadic, and `xor` writes EFLAGS.

## Settled by design

- **Pass order carries meaning.** The loop passes read the raw graph, so they run
  before the rewrite, and hoisted code is then rewritten like the rest. Forwarding runs
  before LICM and DSE after forwarding, and again after SCCP. If-conversion runs before mask sinking, and that
  before the vectorizer. `docs/LAYOUT.md` has the whole order with reasons.
- **Control flow stays in CFG passes; the e-graph sees values.**
- **Instruction selection is a correctness step.** Extraction fails on a class with no
  machine form, so the isel rules run on every node, past the rewrite depth cap too.
- **A constant has one spelling**: an `Iconst` is sign-extended from its type's width.
- **Operand register class comes from `Op::operand_reg_class()`**, never
  `result_reg_class()`: `cvtsi2sd`, `ucomisd` and `movq` read
  the other class.
- **A conversion's source width rides on the op**, since a reload VReg has no type yet
  when it would be asked.
- **DCE runs twice**: after inlining, and after extraction, where the rules have proved
  branches constant. The second must run before anything is keyed by block index.
- **`BLITZ_PASSES` is the only way to deviate from a level**, as signed deltas. Two
  pipelines are supported and tested, `-O0` and `-O1`.
- **The gate set is fixed.** A new invariant goes inside a run that already happens. A
  battery that grows stops being run between changes.
- **The compiler is not broken on purpose to test the tests.** A fixed bug gets a regression test that fails without
  the fix. A patch per check, each with a compiler of its own to build, cost more upkeep than it was worth.

## Settled by a measurement

These can expire: the code they were measured on moves. Each names what would reopen
it, and the full numbers are in `docs/MEASURED.md`. Read what an entry measured, not
what it seems to settle: "iterated coalescing is worthless" was once read as closing
optimistic coalescing, which then removed 28.5% of copies.

| decision | number | reopen when |
| --- | --- | --- |
| Rewrite each node once, no saturation loop | fixpoint worth 0.39% | the rule set grows a lot |
| No distribution or reassociation rules | `+1.45%` cycles, two kernels 17% and 19% slower | extraction can price register pressure. A loop's own chain is reassociated by a CFG pass, `compile::reassociate` |
| No pressure check in the inliner | four models, none separates the cases | never by pressure alone: refusing loses folding, which pressure cannot see |
| No iterated coalescing | 0 more copies accepted | |
| No joint choice of form and order | ceiling 2.0% to 2.2%, cutoff 3% | the cause of the order effect is found |
| No `movzx` for low masks, no `setcc` arithmetic, no folded plain loads | each slower on the kernel it should have helped | a decision made per loop from `compile::latency` |
| Constant multiplies are shortened after allocation, not in the e-graph | in the e-graph `-12.7%` on one kernel and up to `+53%` on loops of many products | the scheduler counts registers |
| Offset-aware alias analysis stays, though it moves nothing | the generators make no structs | `gen_c.py` does |
