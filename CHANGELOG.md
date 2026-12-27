# Changelog

## Unreleased

### Changed

- `abs`, `labs`, `llabs`, `fabs` and `fabsf` are instructions and not calls: 7.5% fewer cycles in stb_image, 3% in kissfft and cjson.

## 0.12.0 (2026-12-27)

Faster code for programs that are not benchmarks: over 18 of them, 1.08 times the cycles of `gcc -O2`, from 1.30 in 0.11.0.

### Breaking

- `CompileOptions` has the new fields `enable_linear_loop`, `enable_load_hoist`, `enable_split_rounds`, `enable_slot_registers` and `enable_sincos`.
- `BasicBlock` has the new field `rare`, for a block that is not expected to run. It goes to the end of the function.
- `FunctionSource` has the new field `statics`.
- `Inlining` has the new variant `Hinted`, which lets a larger function be inlined.

### Changed

- A counted loop that only shifts and xors, over any number of values, is computed from two small tables: a CRC of one byte.
- A total kept behind a pointer, and an element made from the one before it, stay in a register through the loop.
- A spilled value is read from a register wherever one is free once the code is final: 2.2% fewer cycles over 18 programs, 7% in zlib and zstd.
- A small struct passed or copied by value stays in registers while its members are read and written: 2.8% fewer cycles over 18 programs, 27% in qbe.
- **Fixed a wrong answer**: a loop that stores with a step shorter than the store's width, and loads what the round before stored, read a value that the store of the same round had partly overwritten. 0.11.0 has it.
- Fixed a wrong answer with BMI2 allowed: a carry or overflow read past a `shlx`, `shrx` or `sarx` could come from an
  earlier instruction. 0.10.0 and 0.11.0 have it.
- Fixed a crash of the compiler with AVX2 allowed, on a function that ends in a sum of 32-byte vectors. 0.11.0 has it.
- Functions of tens of thousands of lines compile in less time.
- The debug info has a `static` variable of a block in that block, not in the whole function (`FunctionBuilder::describe_static`).
- Fixed an overflow in the compiler on an access at the very end of the address space.
- A small function is inlined even where it is part of a cycle of calls: 11% fewer cycles in quickjs.
- A store is removed when later ones cover all its bytes, however the addresses are written.
- A loop that treats its first or last round differently runs that round apart, and a value stored for the next round stays in a register beside other stores: 32% fewer cycles in tweetnacl, 5% in kissfft.
- A load that every round of a loop repeats is made once in front of it, and `a[i] += x` is one instruction: 9% fewer cycles in tweetnacl, 2% in coremark.
- A small helper is inlined at every call, however many a function has, and a rotate written with `^` or `+` is one instruction: 12% fewer cycles in monocypher, 4% in quickjs.
- A loop over as many elements as a vector has is straight code, and a local array that several of them fill stays in a register: 19% fewer cycles in minimp3.
- `sin` and `cos` of one angle are one call of the C library's `sincos` (`BLITZ_PASSES=-sincos`): 17% fewer cycles in kissfft.
- A copy of a scalar float between registers is `movaps`, which does not wait for the old value of its destination: 5% fewer cycles in minimp3.
- tinyc links the mathematics library where a program calls it.
- A variable that has no register stays in one stack slot across the joins of a loop.
- A masked value compared with zero is one `test`, also of a byte that was widened first.
- The address of a struct's field is part of each access and takes no register of its own: 1.1% fewer cycles over 18 programs, 3% in sqlite, bzip2 and zstd.
- A block with many multiplications is ordered so that they do not hold up the rest: 7.5% fewer cycles in monocypher.
- A value that most ways into a block have in a register is loaded on the others: 4% fewer cycles in quickjs.
- The bits of a float read as an integer, and the other way round, go from register to register and not through memory.
- tinyc uses `__builtin_expect`, and `inline` makes room for a larger function: 4% fewer cycles in lodepng.
- A state machine whose state is read behind several ways out of its loop gets a copy of the loop per state.

## 0.11.0 (2026-12-25)

Faster code for programs that are not benchmarks: over 18 of them, 1.30 times the cycles of `gcc -O2`, from 1.48 in 0.10.0.

### Breaking

- `Function::noinline` is now `Function::inlining`, an `Inlining`: `ByCost`, `Always` or `Never`.
- `CompileOptions` has the new fields `enable_memory_calls` and `enable_slot_sharing`.

### Added

- `Inlining::Always`, and `always_inline` in tinyc.
- Calls of the C library's `memcpy`, `memmove` and `memset` for up to 64 bytes are loads and stores at `-O1`, and `strlen` of a
  constant string is its length. A function of one of those names that the module defines itself stays a call.
- tinyc: alignment of members and variables, ranges in `case` and in initializers, repeated declarations, hexadecimal floats, binary
  constants, `_Static_assert`, `_Alignof`, compound literals outside of functions, and more of gcc's attributes.

### Changed

- Values that are spilled to the frame share a slot where they are not needed at once. Frames are smaller, and a variable that
  lives on the stack is no longer copied from slot to slot (`BLITZ_PASSES=-slot-sharing`).
- The arms that a constant argument rules out are removed as soon as a call is inlined, so they no longer count in the size of
  the function.

### Fixed

- The debug info said of `static` functions and variables that other files can name them.
- tinyc ignored `__attribute__((aligned(N)))` on the members of a struct, which then was laid out unlike gcc's.

## 0.10.0 (2026-12-25)

Code for a given processor, with vectors of 32 bytes where it has AVX2, calls that are always a jump, and code that runs
in the process that compiled it.

### Breaking

- `CompileOptions` has the new field `cpu`, and `EffectfulOp::Call` has `must_tail`.
- `Type`, `VecOp`, `SseOp` and `MachInst` have new variants, among them `Type::V256`.
- `SseOp::result_type` takes the type of the first operand.

### Added

- `CompileOptions::cpu`: what the processor has past the x86-64 baseline. With it, `popcnt`, `lzcnt`, `andn`, `blsr`, `blsi`, `blsmsk`,
  `shlx`, `shrx`, `sarx` and `rorx` are used. tinyc takes `-march=x86-64-v2`, `-v3` and `native`, and `-mpopcnt`, `-mlzcnt`, `-mbmi` and `-mbmi2`.
  `BLITZ_CPU` sets it for a whole test run.
- With SSE4.1 (`x86-64-v2`, `-msse4.1`), vectorized loops use `pminsd`, `pmaxsd` and their kin, and `pmulld`.
- With AVX2 (`x86-64-v3`, `-mavx2`), loops are done in vectors of 32 bytes, and `Type::V256` is a type.
- `FunctionBuilder::tail_call` and `tail_call_value` end a block with a call that is a jump at every level, stack arguments
  included, or fail to compile. `EffectfulOp::Call` has the field `must_tail`. tinyc has `__attribute__((musttail))`.
- `emit::jit::LoadedCode` loads an `ObjectFile` into the running process, to call its functions without a linker. `tinyc -run`
  runs a program that way.

### Changed

- A zero extension takes its operand's register where it can, and is left out where the bits are clear already.
- A shift's count is not masked or extended first: the processor reads only the bits that matter.
- A value cut to a narrower type that holds it, and widened back, is left alone.
- tinyc: `goto *table[x]` is one load less.

### Fixed

- **Wrong code in every version so far**: a division by a variable could run where the program does not come to it, and
  stop it with an arithmetic exception. `if (d != 0) { .. 100 / d .. }` was computed in front of the loop it is in, or above
  the test where two branches need it, and `100 / d` before a call that exits when `d` is zero.
- The compiler overflowed, which a build with overflow checks reports, on a loop whose constant limit is the last value of
  its type.
- Extraction could choose a form of a value that needs a loop's counter for a use in front of the loop. It was seen only
  under `BLITZ_STRESS`, since such a form costs more, and it is now ruled out.

## 0.9.0 (2026-12-25)

Code for shared libraries, integers twice as wide as a register, arithmetic that says when it overflowed, stack space
sized at run time and jumps to a computed place.

### Breaking

- `PseudoOp::GlobalAddr` has a second field, the `SymbolModel` its address is found by.
- `Linkage` has two new variants, `Weak` and `Hidden`, `Callee` has `ThreadLocal`, `SyncOp` has `StackAllocate`,
  `StackSave` and `StackRestore`, and `CondCode` has `Overflow` and `NoOverflow`.
- `ObjectFile` has a new field, `weak_references`. `MachInst::CallDirect`, `FrameRules` and `FrameLayout` have new fields too.

### Added

- Position-independent code: `FunctionBuilder::symbol_addr` finds a symbol through the global offset table, and
  `thread_local_addr_in_library` a thread-local variable from a shared library.
- Weak and hidden symbols, weak references, and functions the loader runs at the start and the end.
- `add_wide`, `sub_wide` and `mul_wide`, on integers in two registers, with `adc`, `sbb` and the wide `mul`.
- `overflowing`: a sum, difference or product and whether it fitted, read from the flags of the operation itself.
- `rotate_left`, `rotate_right`, `byte_swap` and `count_ones`. A rotate by a variable written as two shifts is
  found and becomes `rol`.
- `stack_allocate`, `stack_save` and `stack_restore`.
- `jump_table`: a jump to one of a list of blocks by its number, without a check of the range.
- tinyc: `__int128`, `-fPIC` and `-shared`, `__attribute__` with `weak`, `visibility`, `constructor` and `destructor`, the
  bit and overflow built-ins, `__builtin_expect`, `alloca`, arrays of variable length, `goto *`, `_Generic` and
  statement expressions.

### Fixed

- A function whose split plan does not colour is planned again for fewer registers, up to four times, before the
  allocator spills on its own. Such functions have about a third fewer spills.
- A vectorized product of 64-bit integers and -1 stopped a compiler built with overflow checks. It is one subtraction
  now instead of 64 shifts and additions.
- Functions with more than ten parameters on the stack could fail to compile at `-O1` with "register pressure
  overshoot". A parameter that came in a register was taken to need it until every other was loaded. A function of
  fifteen `int` parameters is 31% shorter now.

## 0.8.0 (2026-12-25)

Compiles Lua, zlib and stb_image. A `switch` can go through a jump table, functions and variables can be local to their
object file, and large functions compile many times faster. Code with many values in use across calls is faster too: Lua
takes 21% fewer cycles.

### Breaking

- `Function`, `FunctionInfo` and `GlobalInfo` have a new field, `linkage`, and `ObjectFile::append_code` a parameter for it.
- `Function` has a new field, `calls_returning_twice`: set it on a function that calls `setjmp` or the like.
- `EffectfulOp` has a new variant, `Switch`, and `MachInst` one for the jump it becomes.
- `SymbolTable::add_defined` replaces `add_local_object`, `add_function` and `add_object`.

### Added

- Functions and variables that only their own object file sees: `Linkage::Local`. A local function that nothing leads to
  is left out of the object.
- `FunctionBuilder::switch` goes to one of many blocks by an integer's value, through a table where at least 8 cases lie
  close together. tinyc's `switch` uses it.
- tinyc: `static` functions and variables are local to their file, and unary `+`. It compiles zlib and stb_image.
- tinyc: `__attribute__((returns_twice))` and `noreturn`, and the address of a member of a constant address where only a
  constant can be. It compiles Lua, which passes its own tests.

### Changed

- At `-O0`, values that only one block names share their stack slots with those of other blocks, which makes the frames of
  large functions much smaller.
- At `-O1`, a value computed again in a block serves every block below it.
- At `-O1`, a value computed as an address no longer keeps its operands in registers up to a call that takes it or a store
  that writes it.
- At `-O1`, where more values are live across a call than registers survive it, the ones read least go to the stack, and no
  more of them than needed. Lua takes 21% fewer cycles.
- At `-O1`, a float total that is not read after a call stays in its register when a call follows its loop.
- At `-O1`, two vectors a round share a load where a loop reads its neighbours, and a loop that goes on where another stopped
  uses that one's pointers. The benchmark that spreads heat over a grid takes 12% fewer cycles.
- At `-O1`, a value moved to the stack leaves its register in every block, where it could be stored many times over and
  keep the register all the same.

### Fixed

- Compile time grew with the square of the number of functions in a module.
- Compile time grew with the square of a function's size in many passes. A function of 26,000 lines that took 39 seconds at
  `-O1` takes 3.5.
- A call with many arguments failed to compile when it passed values on the stack that it, or another call, also passes in
  registers.

## 0.7.0 (2026-12-24)

Fixes two cases of wrong code at `-O1` that 0.6.0 can produce, so upgrading is recommended. Functions can be called
through a pointer, return two values, and take structs by value and `...` as the System V ABI has them. The generated
code is as fast as that of 0.6.0 on the 40 benchmark programs.

### Breaking

- `EffectfulOp::Call` has `callee`, a `Callee`, instead of `func`: a function's name or a value that holds its address.
- `SourceType` has a new variant, `Function`, and `MachInst` one, `TailCallIndirect`. `setup_call_args` takes the address
  to call, if it has to be moved out of the way of the arguments.
- `ir::source::Member` has a new field, `bits`, for a bit-field.
- `EffectfulOp::Ret` has `vals`, a list, instead of `val`. `PseudoOp` has a new variant, `SecondResult`.
- `PureOp`, `MachOp` and `MachInst` have a new variant each for a bit scan: `BitScan`, `X86BitScan` and `BitScan`.
- `Function::param_types` and `EffectfulOp::Call::arg_tys` are lists of `ArgType`, a value's type or a copy of memory.
  `FunctionBuilder::call_with` and `call_value` take `Arg`s.

### Added

- Calls through a pointer: `FunctionBuilder::call_value`. One at the end of a function is a jump. One whose address turns
  out to be that of a known function is a call of that function, which can be inlined.
- Functions that return two values, in the registers the System V ABI names: `FunctionBuilder::ret_values`.
- Arguments that are a copy of memory on the stack, as the System V ABI passes a large struct: `Arg::CopyOf`, and
  `FunctionBuilder::with_params` for the function that takes one.
- tinyc: pointers to functions and to arrays, with C's full declarators, and compound literals. It compiles CoreMark
  and tinyexpr.
- tinyc: structs as parameters and results as the System V ABI and `ms_abi` have them, so they can cross to and from
  functions of another compiler.
- tinyc: bit-fields, laid out as gcc has them and described to debuggers.
- Variadic functions can be defined, for the System V ABI: a last parameter that is an `ArgType::Copy` of no bytes is the
  address of the stack arguments that have no name.
- The number of the lowest or highest bit set in an integer: `FunctionBuilder::lowest_bit` and `highest_bit`.
- tinyc: `__attribute__((packed))` structs, and gcc's builtins for counting zeros, copying memory and unreachable code. It
  compiles lz4 and minimp3.
- tinyc: functions with `...`, whose `va_list` is gcc's and libc's, and functions and `extern` variables declared in
  functions.

### Fixed

- With debug assertions on, a vectorized loop whose counter steps past the greatest signed
  value of its type at the end, such as an unsigned one, no longer panics the compiler.
- At `-O1`, a loop that carries more values than there are registers could compute wrong results after it: the next round's
  value was stored where the code after the loop still read the last one's.
- At `-O1`, a branch could go the wrong way when both ways out moved values into registers and the way it jumps to was laid
  out next.
- A call that passes other types than the function is defined with was inlined as if it passed those.
- At `-O1`, a call with many arguments passed on the stack could get a wrong value: the pair of an addition's result and
  its flags was spilled as if it were one value, and read before it was written.

## 0.6.0 (2026-12-24)

Fixes wrong code at `-O1` that every earlier version can produce, so upgrading is recommended. Interrupt handlers and
privileged instructions can be written as IR, and very long blocks compile in a fraction of the time. The speed of the
generated code is that of 0.5.0: the 40 benchmark programs compile to the same instructions.

### Breaking

- `CallConv` has a new variant, `Interrupt`, and `ArgLoc` one for it, `Address`. `RegisterFile` and
  `FrameRules` have a new field, `sse`, and `FrameLayout` has `gives_back`.
- `FunctionInfo::unwind` is an `UnwindTable`: the steps, and the convention the function is entered by.
- `MachInst` has new variants, `Cld`, `Iretq`, `LockAluMR` and `LockFetchLoop`.
- `SyncOp::FetchAdd` is now `SyncOp::Fetch(AluOp::Add)`, and `SyncOp::VolatileStore` is `SyncOp::Store`, which serves an
  atomic store with release order too.
- `GlobalInfo` has a new field, `addresses`, `SourceType::Struct` has `is_union`, and
  `GlobalVariable` has `symbol` and `function`. `inline_module` takes the names whose
  addresses the module's data holds.
- `compile_module_with_globals` no longer takes the names of external variables, and `ObjectFile::externals` is gone:
  whatever the code names and the module does not define is external.

### Added

- Interrupt handlers as ordinary functions: `CallConv::Interrupt`, and `__attribute__((interrupt))` in tinyc. They
  save every register they touch, can read and change what the processor pushed, and return with `iretq`. Debuggers
  find their way from a handler to what it interrupted.
- `FunctionBuilder::instruction`, for `in`, `out`, `cli`, `sti`, `hlt`, `lidt`, `pause` and `rdtsc`. tinyc has them as
  `__inbyte`, `__outbyte`, `_disable`, `_enable`, `__halt`, `__lidt`, `__builtin_ia32_pause` and `__builtin_ia32_rdtsc`.
- Atomic `sub`, `and`, `or` and `xor`: `SyncOp::Fetch`. One whose result nobody reads becomes a single `lock` instruction.
- `FunctionBuilder::compiler_fence`, a fence with acquire and release order, which takes no instruction.
- tinyc has every `__atomic_fetch_*` and `__atomic_*_fetch` but `nand`, `__atomic_signal_fence` and the `__ATOMIC_*` names,
  and a release or relaxed store no longer costs an `xchg`.
- In tinyc, a function's name is its address where it is not called.
- A global can hold the addresses of functions and other globals: `GlobalInfo::addresses`.
- Unions and the `static` variables of functions in the debug info.
- tinyc has `switch`, `goto`, `typedef`, `enum`, `union`, `static` variables in functions, members without a name, full
  initializers with designators, constant expressions, `sizeof` of an expression, and bodies without braces. It compiles
  AES, SHA-256, Monocypher, TweetNaCl, FastLZ, QOI and eight more programs from other projects, which print what gcc's builds print.

### Changed

- A long block with more values in use than registers compiles in a fraction of the time, with fewer spills: 1000
  statements took 54 seconds and take half of one.

### Fixed

- Wrong code at `-O1`: a condition used on both sides of a call that returns nothing was computed once, and the branch
  after the call read the flags the call had left. Every earlier version has this.
- The compiler panicked on a loop whose stepped address is read again after the loop.
- In tinyc, `continue` in a `do` loop skipped the condition.
- `whole_program` removed a function that only had its address taken.
- The address of a function outside the module made `ObjectFile::finalize` panic.

## 0.5.0 (2026-12-24)

Loops over floats, loops that mix element sizes and loops that search for a largest value are now vectorized,
and division by a constant no longer divides. Over the 40 benchmark programs the code takes 34% fewer cycles
than `gcc -O2` and 13% fewer than `clang -O2`.

### Breaking

- `EffectfulOp::Load` has a new field, `within`: the object the load reads a part of.
- `FunctionBuilder::load_field` promises that the whole aggregate can be read. Use `load` on the
  field's address where only the front of it was allocated.
- `x86::inst::FloatOp` is now `ir::vector::FloatOp`, and `VecOp` and `SseOp` have new variants for
  floats.
- `PureOp::Lookup` and `MachOp::X86Lookup` are new variants: an entry of a constant table. So are
  `PureOp::MulHi` and `MachOp::X86MulWide`: the high half of a 128-bit product. `Op::is_division` is now
  `Op::uses_rax_rdx`.
- `CompileOptions` has new fields: `enable_branch_facts`, `enable_exit_edges`, `enable_range_check`,
  `enable_reassociate`, `enable_tail_cycle` and `enable_xor_tables`.
- `BuildError` has a new variant, `StackSlotAlign`, and `MachInst` has several for vectors, wide multiplies and
  sign-extending loads.

### Changed

- Loops that turn integers into floats, or store `double`s or 64-bit integers beside `int`s, are done a vector at a time:
  2.5 times faster over a long array. So are loops whose pointers step differently, such as `double* out` and `int* in`,
  where the bytes they reach are found apart on entry.
- A value kept on the stack is loaded once for instructions in a row that read it, and a constant vector is never stored
  there: 18% fewer reloads in the programs this changes.
- A constant stored in a loop is the store's immediate, a function that returns nothing keeps no value in `rax`, and byte
  accesses are a byte shorter: optimized code shrinks by 0.6%.
- Stack slots keep the alignment they ask for, and one of 16 bytes or more is always aligned to 16. More than 16 is a
  `BuildError::StackSlotAlign`. The alignment was ignored before.
- `out[i + j]` in a loop over `j` that keeps `j` for something else steps no pointer: it is a fixed address plus the
  counter.
- An index known to be small and positive, also one that two branches merge, costs no instruction of its own: 15% fewer
  cycles filling a histogram, 7% on three other loops, and 9% fewer register copies in the code that changed.
- Below a branch that proves a value not negative, dividing it by a constant and widening it take no sign fix: 5% fewer
  cycles writing decimal numbers.
- `FunctionBuilder` folds integer arithmetic on two constants, so loops and range checks with negative constants are
  optimized like any other.
- A constant that a loop passes on its way out is no longer loaded every round.
- A value held between two constants is tested by one compare, loops whose test loads a value have it at the bottom, and
  a sign-extending load is one instruction: 5% fewer cycles reading and writing decimal numbers.
- Multiplies by 11, 13, 25 and the like take two cycles in place of three where a loop waits for them.
- Arrays walked in step share one stepping pointer: 14% fewer cycles in a loop that reads four rows of a grid.
- Loops that keep the position of the largest or smallest beside it are vectorized.
- A vector loop whose length is known only at run time does four vectors a round where it carries a total or
  loads and stores at most twice: 45% fewer cycles for a loop's largest and smallest. Such loops take more bytes.
- Functions that call each other in tail position, as `even` and `odd` do, become one loop: 36% fewer cycles on
  the benchmark with that shape.
- A loop's integer sum adds what the previous round left last, scalar or in vectors: 31% fewer cycles where a
  stored element is read back by the next round, 35% on a plain sum over an array of constant length.
- A vector loop that does several vectors a round steps a pointer where the addressing mode does not hold the
  address, and stores single lanes straight from the vector register.
- Division and remainder by a constant are multiplies and shifts, for every integer type: 36% to 51% fewer
  cycles in a loop that waits for each quotient.
- A chain of shifts and xors over one value, as in a CRC computed bit by bit, is read from one or two
  tables of 16 entries: 2.2 to 4 times as fast on CRCs of 32 and 16 bits. Each formula adds up to 128
  bytes of tables, 256 for a 64-bit one.
- Loops that compute and store `float` or `double` values are vectorized, also where `if`s choose the
  value, and so is a nest that computes one float total per element. Every element is rounded as the
  scalar loop rounds it. A single total over the loop stays scalar.
- A constant converted between `float` and `double` is a constant of the other type.
- An `if` that picks one of two fields of a struct loads both and picks without a branch, as in a
  search tree's step to its left or right child. Lookups with random keys take 14% to 62% fewer
  cycles, and a tree that has become a list takes 31% more.

## 0.4.0 (2026-12-23)

Blitz can now build code it had no way to express: atomics, thread-local variables, inline assembly,
kernels, and functions with the Windows calling convention. Debuggers get backtraces, source lines
and variables. Over the 40 benchmark programs the code takes 21% fewer cycles than `gcc -O2` and 4%
more than `clang -O2`.

### Breaking

- `GlobalInfo::align` is now `GlobalInfo::placement`, and `GlobalInfo` has a new field,
  `thread_local`.
- `Function` has new fields: `conv`, `machine_code`, `placement` and `source`. `FunctionInfo` has
  `placement`, `unwind` and `source`, and `ObjectFile` has `module_source`.
- `EffectfulOp` has a new variant, `Sync`, and its variants other than `Jump` carry a source line.
  `Op::CallResult` carries the call's convention.
- `CompileOptions` has new fields: `red_zone`, `sse`, `enable_store_join` and `enable_block_join`.
- `schedule::ScheduleDag` and `schedule::schedule` are gone. The order of a block is decided in
  `compile`.
- The register lists in `x86::abi` (`GPR_ARG_REGS`, `CALLEE_SAVED` and the others) are now methods
  of `CallConv`.

### Changed

- A loop whose `if` and `else` both store to one element is vectorized, and runs about 4 times
  faster. So is one where only the `if` stores, if the element is in a local array no other
  code can reach or was stored to earlier in the same round.

- A loop around a loop, such as a matrix product, is vectorized when its size is a variable and
  when its arrays are pointers, and takes less than half the time from 8 by 8 up. Products
  smaller than 4 by 4 with a variable size get about a third slower.

- A chain of branches that only choose the next one's value is branch-free, and one comparison
  that chooses two values is made once.

- A loop that finds the largest or smallest 32-bit element is vectorized and takes less than
  half the time.

- A loop that walks down a column, `b[k * n + j]`, adds to a pointer where it multiplied and
  is about a quarter faster. A matrix product of variable size gains a fifth.

- A narrow element computed from a wider value, `out[i] = (a[i] * w + b[i] * v) >> 8`, is
  vectorized, and runs about 6 times faster.

- Instructions are ordered from the end of a block, together with its loads, stores and calls.
  Fewer values go to the stack, and the benchmark programs take 2.5% fewer cycles.

- A loop that reads its counter only in addresses, some of them `a[i]` and some `b[i - 1]`,
  steps pointers and has no counter. An edit distance takes 13% fewer cycles.

### Added

- Code for a kernel can leave the red zone and the SSE registers alone:
  `CompileOptions::red_zone` and `CompileOptions::sse`, or `tinyc -mno-red-zone -mno-sse`.
- A function or a global can go to a section of its own and have a larger alignment:
  `Function::placement` and `GlobalInfo::placement`, which replaces `GlobalInfo::align`.
  tinyc has `__attribute__((section("name"), aligned(4096)))`.
- Thread-local variables: `GlobalInfo::thread_local` for one the module defines, and
  `FunctionBuilder::thread_local_addr` for its address. tinyc has `_Thread_local` and
  `__thread`.
- The Windows calling convention, per function and per call: `Function::conv` and
  `FunctionBuilder::call_with` take a `CallConv`. tinyc has `__attribute__((ms_abi))`. Object
  files are still ELF.
- `ObjectFile::append_code` adds a function that is machine code already. tinyc has
  `__attribute__((naked))` functions with it, whose body is `asm` statements.
- Assembly inside a function. `FunctionBuilder::machine_code` runs a `MachineCode`: bytes, the
  registers they read and write, and what they overwrite. tinyc has gcc's `asm` statements
  with it, operands, clobbers and names included. There is no `asm goto` and no operand in an
  XMM register.
- Volatile and atomic accesses: `FunctionBuilder::sync` loads, stores, exchanges,
  compare-exchanges and adds, and `FunctionBuilder::fence` orders everything around it. Every
  atomic operation is sequentially consistent.
- Object files carry unwind tables (`.eh_frame`), so debuggers, profilers and `backtrace()`
  can walk the stack from any instruction. `FunctionInfo` has a new field, `unwind`.
- Source lines for debuggers. A frontend calls `FunctionBuilder::set_line` as it builds and
  names the file in `ObjectFile::module_source`, and the object gets DWARF 5 debug sections,
  which also describe each function and the calls inlined into it. The code
  is the same with and without. `EffectfulOp`s other than `Jump`, `Function` and
  `FunctionInfo` have new fields for it.
- Variables for debuggers. `FunctionBuilder::describe_variable` names a stack slot and its type
  (`ir::source`). `tinyc -g -O0` keeps every variable in memory and describes it, so `print x`,
  `info locals` and `print *p` of a struct work.

### Fixed

- A store could go to a wrong address when registers were scarce and its address was also used
  for something else.
- tinyc read the dimensions of an array of arrays backwards, so elements of `int m[2][3]`
  overlapped.
- An object file listed the functions it defines as undefined symbols too.

## 0.3.0 (2026-12-23)

Faster code: 21% fewer cycles than `gcc -O2` over the 24 benchmark loops, where 0.2.2 was
level with it. Compiling is faster too, most of all for functions with many loops.

### Changed

- A loop whose `if`s only choose a value is vectorized, with compares as masks. A loop whose
  `if` guards a lot of work that almost never runs gets slower.
- A function that calls itself in tail position becomes a loop the loop passes can see.
- A loop that only counts and sums is replaced by its formula.
- Short loops with a constant number of rounds are unrolled where that lets the loop around
  or inside them be vectorized.
- A vector loop of constant length does up to four vectors per test of its counter.
- Loops that read every third to eighth element, or some fields of a wide record, are
  vectorized. They take about half the time when the data is in cache.
- Right shifts are vectorized, and so are loops that read one fixed element every time.
- An array element read again under a branch or after one is not loaded again. Loops like
  `if (a[i] > 10) { sum = sum + a[i]; }` are vectorized and run 4 to 10 times faster.
- A multiply by a constant such as 7 or 17 takes two cycles in place of three in loops that
  wait on it.
- Integer constants are no longer moved out of loops, which frees registers in them.
- Compile time grows much more slowly with the number of loops in a function: one with 800
  loops takes 0.9 s where 0.2.2 took 5.4 s.

### Added

- `CompileOptions` has four new fields: `enable_tail_loop`, `enable_closed_form`, `enable_unroll`
  and `enable_const_mul`. Code that lists every field has to name them. `VecOp` and `SseOp`
  have new variants, which an exhaustive `match` has to cover. `FunctionBuilder` is unchanged.
- Examples: `branches` and `closed_form`.

## 0.2.2 (2026-12-22)

Fixes wrong code that ordinary programs can hit, and a compiler crash new in 0.2.1.
`FunctionBuilder` and `CompileOptions` are unchanged.

### Fixed

- **Wrong code** in every earlier version, at both levels: a function that computed `a < b`
  on unsigned values and also `0 - (a == b)`, or the negation of another comparison of the
  same two values, got `0 - (a < b)` for it.
- Some large functions did not compile at `-O1`: the register allocator gave up on
  spilling with registers to spare.
- `0.2.1` crashed on some functions with many live values and more call arguments than
  argument registers.
- A load that only a branch never taken used could stop the function from compiling.
- A function that passed both the quotient and the remainder of a division on the stack of
  one call could fail to compile at `-O1`.
- A debug build of `blitzgen` panicked on a loop counting down from the lowest 64-bit value,
  and on addresses with offsets near the ends of the 64-bit range.

### Changed

- `compile` refuses a function whose `ret` does not match its signature: a value where no
  return type is declared, or none where one is.
- The public module `test_utils` is gone. `objdump_disasm` is now in `disasm`.

## 0.2.1 (2026-12-22)

Fixes two cases of wrong code. `FunctionBuilder` and `CompileOptions` are unchanged.

### Fixed

- `srem` and `urem` on `I8` returned a wrong value.
- `select` gave a wrong value when it chose between floats, and when it was asked for float
  equality (`OrdEq`, `UnordNe`) with values other than 1 and 0.

### Changed

- Compiling a large file at `-O1` takes 14% less time.
- The compiler reports an internal inconsistency as an error or a panic in places where it
  used to assume a 64-bit value or a general-purpose register.
- Compiler internals moved, mostly in `regalloc`. They are public but not stable. Outside
  `egraph`, `regalloc` and `x86`, `ir::print::print_function_ir` takes different arguments,
  and `Op::is_fp_op`, `Op::has_cross_class_operands` and `ProgramPoint::barrier_point` are
  gone.

## 0.2.0 (2026-12-22)

Generated code is about twice as fast. Over the 24 benchmark loops, blitz takes 1.00 times
the cycles of `gcc -O2`, down from 2.11. Against `clang -O2` it takes 1.28 times, down
from 2.70.

### Upgrading from 0.1.0

- `CompileOptions` lost `opt_goal` and `saturation_limit`, and gained a switch for each new
  pass. Code that builds it from `CompileOptions::default()` or `CompileOptions::o0()` and
  does not set those two fields needs no change.
- `Type` has a new variant, `V128`, so an exhaustive `match` on it needs another arm.
- A function whose signature the calling convention cannot implement is now a
  `CompileError`, for example one with three return values. `0.1.0` accepted that one.
- No `FunctionBuilder` method was removed.
- The compiler's internal modules (`egraph`, `regalloc`, `x86`) changed a lot. They are
  public but not stable.

### Added

- A vectorizer for SSE2. It handles sums and other reductions, arrays of records, nested
  loops with constant outer lengths, lengths known only at run time, and pointers that may
  overlap.
- More loop optimizations: strength reduction, stored values carried in a register to the
  next iteration, and state machines specialized per state.
- If-conversion, and load, operate and store combined into one instruction.
- `FunctionBuilder::uint_to_float` and `float_to_uint`.
- `BLITZ_VERIFY=run`, which runs a function after every pass and names the pass that changed
  its result.
- Twelve runnable examples, among them a small language and a Brainfuck compiler.

### Fixed

`0.1.0` compiled these to wrong code:

- `select` on an integer comparison with the constant on the left.
- The sign of a subtraction that wrapped, as in `a - b < 0`.
- A subtraction and a comparison of the same two values with a call between them. At `-O0`
  this did not compile.

### Known problems

- Very large functions with many live values can fail to compile at `-O1`, with an error
  from the register allocator.

## 0.1.0 (2026-08-08)

First release.
