# The Blitz IR

Everything you need to drive [`FunctionBuilder`](../src/ir/builder.rs). Four
ideas, then worked examples.

## The four ideas

**Values are SSA handles, not registers.** `b.add(x, y)` gives you back a
`Value`. It has no name, no register, and no location; where it lives is decided
much later by the allocator. You can use a `Value` as many times as you like,
from any block that the defining block reaches.

**Blocks take parameters instead of phi nodes.** A block declares the values it
receives, and every predecessor supplies them on the edge. There is no phi
placement to get right, and no "which incoming edge was this again" bookkeeping.

**Pure and effectful ops are separated.** Arithmetic is pure: it lives in the
e-graph, gets rewritten and reordered freely, and disappears if nothing uses it.
Loads, stores and calls are effectful: they stay ordered with respect to each
other and keep their place in the block.

A division that may trap is pure, and is still not computed anywhere the program would not come to
it: a branch around it, or a call before it that does not return, keeps it from running.

**`finalize` validates.** It returns `Result<Function, BuildError>`, so a block
with no terminator, an edge passing the wrong number of arguments, or a type
mismatch is caught before any pass runs, not as a panic somewhere in the middle
of the pipeline.

## Types

`I8`, `I16`, `I32`, `I64`, `F32`, `F64`. Both operands of a binary op must have
the same type; use `sext`, `zext` or `trunc` to change width and `bitcast` to
reinterpret bits at the same width.

Integer arithmetic wraps. There is one thing to know when an index is narrower than
an address: the loop optimizations read `sext(i + 1)` as `sext(i) + 1` when it is
part of an address, which is false only where `i + 1` wraps. The two addresses are
then 4 GiB or more apart, so a program that can tell them apart has already left the
object it indexes. If your language gives such a program a meaning, keep the index
in `I64`.

Two types exist that you do not construct directly. `Flags` is what `icmp` and
`fcmp` produce, and it only feeds `select` and `branch`. `Pair` is how
multi-output machine instructions carry their results internally.

## Straight-line code

```rust
use blitzgen::compile::{CompileOptions, compile};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::types::Type;

// fn add(a: i64, b: i64) -> i64 { a + b }
let mut b = FunctionBuilder::new("add", &[Type::I64, Type::I64], &[Type::I64]);
let p = b.params().to_vec();
let sum = b.add(p[0], p[1]);
b.ret(Some(sum));

let obj = compile(b.finalize()?, &CompileOptions::default(), None)?;
```

`params()` returns the incoming values in declaration order. `ret(None)` returns
void.

That compiles to two instructions, with the addition folded into the address
unit:

```asm
add:
    lea    (%rdi,%rsi,1),%rax
    ret
```

## Branches and loops

A block is created with `create_block()`, or `create_block_with_params(&[types])`
when it needs to receive values; the second form hands back a `Value` per
parameter. `set_block(id)` chooses where subsequent ops are appended. Each block
ends with exactly one terminator: `jump`, `branch`, `switch` or `ret`.

Both `jump` and `branch` carry the arguments for their targets, which is where
a phi would otherwise go. A loop is then just a block that jumps back to itself
with updated arguments:

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::condcode::CondCode;
# use blitzgen::ir::types::Type;
// fn sum_to(n: i64) -> i64 {
//     let (mut acc, mut i) = (0, 1);
//     while i <= n { acc += i; i += 1; }
//     acc
// }
let mut b = FunctionBuilder::new("sum_to", &[Type::I64], &[Type::I64]);
let n = b.params()[0];

// The header carries the loop-carried state: (acc, i).
let (header, hdr) = b.create_block_with_params(&[Type::I64, Type::I64]);
let body = b.create_block();
let (exit, exit_p) = b.create_block_with_params(&[Type::I64]);

let zero = b.iconst(0, Type::I64);
let one = b.iconst(1, Type::I64);
b.jump(header, &[zero, one]);

b.set_block(header);
let (acc, i) = (hdr[0], hdr[1]);
let cond = b.icmp(CondCode::Sle, i, n);
b.branch(cond, body, exit, &[], &[acc]);   // args for the taken / not-taken edge

b.set_block(body);
let acc2 = b.add(acc, i);
let one2 = b.iconst(1, Type::I64);
let i2 = b.add(i, one2);
b.jump(header, &[acc2, i2]);               // back edge updates the state

b.set_block(exit);
b.ret(Some(exit_p[0]));

let func = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`sum_to(100)` returns 5050. Note that nothing here mentions a register or a
stack slot, and the loop-carried values are ordinary parameters.

### One of many blocks

`switch` goes to the block of the case that an integer equals, or to a default. Its targets
take no arguments:

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::types::Type;
let mut b = FunctionBuilder::new("days_in", &[Type::I32], &[Type::I32]);
let month = b.params()[0];
let (short, shorter, long) = (b.create_block(), b.create_block(), b.create_block());
b.switch(month, &[(2, shorter), (4, short), (6, short), (9, short), (11, short)], long);
for (block, days) in [(short, 30), (shorter, 28), (long, 31)] {
    b.set_block(block);
    let days = b.iconst(days, Type::I32);
    b.ret(Some(days));
}
let func = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Eight or more cases that lie close together become a jump through a table of addresses.
Fewer, or cases far apart, are found by comparing.

### Variables, if you would rather not place parameters

A frontend for a language with assignment can let the builder work the parameters out.
`declare_var(ty)` makes a variable, `def_var` assigns it in the current block.
`use_var` reads it, adding a block parameter wherever two assignments meet. In exchange,
call `seal_block(id)` once every jump into a block has been emitted: right after the
branch for the arms of an `if`, and after the back edge for a loop header.

[`examples/language.rs`](../examples/language.rs) compiles `while` and `if` this way.

## Memory

`store(addr, val)` and `load(addr, ty)` take an address as a `Value`, so pointer
arithmetic is just arithmetic; the optimizer folds what it can into x86
addressing modes:

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::types::Type;
// fn bump(p: *mut i64) -> i64 { *p = 7; return *p + 1; }
let mut b = FunctionBuilder::new("bump", &[Type::I64], &[Type::I64]);
let p = b.params()[0];
let seven = b.iconst(7, Type::I64);
b.store(p, seven);
let v = b.load(p, Type::I64);
let one = b.iconst(1, Type::I64);
let r = b.add(v, one);
b.ret(Some(r));
# let _ = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`set_line(line)` says which source line the ops built after it are for, and the first call
where the function starts. Set `module_source` on the `ObjectFile` and debuggers can use them.

Debuggers show a variable that is in one stack slot for as long as it is in scope.
`describe_variable(name, type, slot, is_parameter)` says so, `open_scope` and `close_scope` go
around a block that declares some, and `describe_return` gives the function's type. The types
are `SourceType`s in `ModuleSource::types`, which name each other by index, and the global
variables are in `ModuleSource::globals`. The slot has to hold the value at every statement.
Compile at `-O0` for that, since the passes above it move, merge and drop stores.

An access that has to happen exactly as written, for a device register or for another
thread, is a `sync` with a `SyncOp`. No pass moves, merges or drops one, or carries what it
knows of memory across it.

```rust
let status = b.sync(SyncOp::Load, port, &[], Type::I32);           // volatile or atomic
b.sync(SyncOp::Store, port, &[v], Type::I32);                      // volatile or release: a plain `mov`
b.sync(SyncOp::AtomicStore, flag, &[one], Type::I32);              // seen by all before it ends
let old = b.sync(SyncOp::Fetch(AluOp::Add), count, &[one], Type::I64); // the value before
let old = b.sync(SyncOp::CompareExchange, p, &[expected, new], Type::I64);
b.fence();
```

The values are integers for all but the volatile forms. A result comes back as `Option`,
`None` for the stores.

Some instructions do what no operation of the IR means: port access, turning interrupts on and
off, `pause`, `rdtsc`. `Instruction` lists them, and they are under the same rule as a `sync`.

```rust
let cycles = b.instruction(Instruction::Rdtsc, &[], Type::I64);
b.instruction(Instruction::Out, &[port, byte], Type::I8);
```

Any other goes in as `machine_code`. You assemble it, blitz puts each operand in the register you
name.

```rust
let read_page_fault_address = MachineCode {
    code: vec![0x0f, 0x20, 0xd0], // mov rax, cr2
    relocations: vec![],
    inputs: vec![],
    output: Some(Reg::RAX),
    clobbers: vec![],
    uses_stack: false,
};
let address = b.machine_code(read_page_fault_address, &[], Type::I64);
```

It has one result, so leave any other in memory the code gets the address of. Code that
pushes or calls says so in `uses_stack`. RSP, RBP and R11 cannot be operands, and RSP and RBP cannot be clobbers.

Store-to-load forwarding replaces that `load` with the 7 that was just stored,
and the addition then folds. `bump` never reads memory back; the store stays
because it is observable, and the return value is a constant:

```asm
bump:
    mov    $0x7,%rcx
    mov    $0x8,%rax
    mov    %rcx,(%rdi)
    ret
```

For locals, `create_stack_slot(size, align)` reserves frame space and
`stack_addr(slot)` gives you its address as an `I64` value; `alloc_layout` below
does both from a struct layout. `global_addr(name)` does the same for a named
global.

The address of a symbol that another library may define comes from
`symbol_addr(name, SymbolModel::Got)`. Code for a shared library needs that for every symbol
it does not keep to itself, and `thread_local_addr_in_library` for thread-local variables.

`stack_allocate(bytes)` takes stack space whose size is known at run time. It is freed when
the function returns, or when `stack_restore` gets what `stack_save` returned before it.

## Integers past 64 bits, and overflow

An integer of 128 bits is a pair of `I64`s, the low one first. `add_wide`, `sub_wide` and
`mul_wide` compute with them and use the carry flag for it. Comparisons, shifts and
logic are built from the halves.

`overflowing(op, is_signed, a, b)` returns the result, flags, and the condition under which it
did not fit:

```rust
let (sum, flags, lost) = b.overflowing(Arith::Add, true, x, y);
let overflowed = b.select(lost, flags, one, zero);
```

## Structs

There is no struct type, and you do not need one. A struct is a block of memory
plus a constant offset per field, so the layout is the frontend's decision —
padding rules belong to your source language, not to the backend — and blitz only
ever sees the resulting integers.

`Layout` works those integers out for you. `Layout::c` applies C and SysV rules,
`Layout::packed` adds no padding, `Layout::array` strides by the element's size,
and `Layout::explicit` takes offsets you state outright:

```rust
# use blitzgen::ir::layout::Layout;
# use blitzgen::ir::types::Type;
// struct Point { int x; int y; long tag; }
let point = Layout::c(&[Type::I32, Type::I32, Type::I64]);
assert_eq!(point.offsets(), [0, 4, 8]);
assert_eq!(point.size(), 16);
assert_eq!(point.align(), 8);
```

`field_addr`, `load_field` and `store_field` then address a field by index, using
the field's own type as the access width:

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::layout::Layout;
# use blitzgen::ir::types::Type;
# let point = Layout::c(&[Type::I32, Type::I32, Type::I64]);
// fn dot(p: *const Point) -> i64 { p->x * p->y + p->tag }
let mut b = FunctionBuilder::new("dot", &[Type::I64], &[Type::I64]);
let p = b.params()[0];

let x = b.load_field(p, &point, 0);      // I32, at offset 0
let y = b.load_field(p, &point, 1);      // I32, at offset 4
let tag = b.load_field(p, &point, 2);    // I64, at offset 8

let prod = b.mul(x, y);
let prod = b.sext(prod, Type::I64);      // widen before adding to the I64 tag
let r = b.add(prod, tag);
b.ret(Some(r));
# let _ = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

A *local* struct is a stack slot sized and aligned from the same layout:

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::layout::Layout;
# use blitzgen::ir::types::Type;
# let point = Layout::c(&[Type::I32, Type::I32, Type::I64]);
let mut b = FunctionBuilder::new("local", &[], &[Type::I64]);
let base = b.alloc_layout(&point);       // stack slot + its address

let six = b.iconst(6, Type::I32);
b.store_field(base, &point, 0, six);     // p.x = 6
let tag = b.load_field(base, &point, 2);
b.ret(Some(tag));
# let _ = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Arrays use `elem_addr(base, index, elem_size)`, which is `base + index *
elem_size` written the way the addressing-mode rules expect, so an element size
of 1, 2, 4 or 8 folds into the scale:

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::types::Type;
// fn nth(a: *const i64, i: i64) -> i64 { a[i] }
let mut b = FunctionBuilder::new("nth", &[Type::I64, Type::I64], &[Type::I64]);
let p = b.params().to_vec();
let addr = b.elem_addr(p[0], p[1], 8);
let v = b.load(addr, Type::I64);
b.ret(Some(v));
# let _ = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

That is one instruction, the index scaled inside the addressing mode:

```asm
nth:
    mov    (%rdi,%rsi,8),%rax
    ret
```

Prefer these over hand-written `add`/`iconst`. The rules that fold arithmetic
into an addressing mode match on *structure*, so an address built a different way
can silently miss the fold and cost an instruction with nothing to report it.
Going through `offset`, `elem_addr` and the field helpers is the supported way
onto that path. Nothing stops you doing the arithmetic yourself when you need a
shape they do not cover.

Layouts nest. `Layout::compose` takes members rather than types, so a struct can
contain a struct or an array, and a nested field's `ty` is `None` because it has
no single access width — take its `field_addr` and read its own fields.

Two fields of one struct are two locations, and the alias analysis knows it: a
store to `p->x` does not stop a load of `p->tag` being forwarded, because their
`[offset, offset + width)` ranges do not overlap.

## Tagged enums

A tagged enum is a struct whose first field is the tag and whose second is a
payload sized for the widest variant. Declare the payload at that width and read
it with the variant's own type:

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::condcode::CondCode;
# use blitzgen::ir::layout::Layout;
# use blitzgen::ir::types::Type;
// enum Value { Int(i64), Float(f64) }
// as { i64 tag; union { i64; f64 } payload; }
let value = Layout::c(&[Type::I64, Type::I64]);
const TAG: usize = 0;
const PAYLOAD: usize = 1;
const TAG_INT: i64 = 0;

// fn as_i64(v: *const Value) -> i64 {
//     match v { Int(i) => i, Float(f) => f as i64 }
// }
let mut b = FunctionBuilder::new("as_i64", &[Type::I64], &[Type::I64]);
let v = b.params()[0];

let int_arm = b.create_block();
let float_arm = b.create_block();
let (done, done_p) = b.create_block_with_params(&[Type::I64]);

let tag = b.load_field(v, &value, TAG);
let want = b.iconst(TAG_INT, Type::I64);
let is_int = b.icmp(CondCode::Eq, tag, want);
b.branch(is_int, int_arm, float_arm, &[], &[]);

b.set_block(int_arm);
let i = b.load_field(v, &value, PAYLOAD);     // the declared type, I64
b.jump(done, &[i]);

b.set_block(float_arm);
let addr = b.field_addr(v, &value, PAYLOAD);  // same address...
let f = b.load(addr, Type::F64);              // ...read as F64
let as_int = b.float_to_int(f, Type::I64);
b.jump(done, &[as_int]);

b.set_block(done);
b.ret(Some(done_p[0]));                       // whichever arm ran passed its value
# let _ = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

The union is the two reads: one address, two types. `load_field` uses the type
the layout declares, so the variant that disagrees takes `field_addr` and names
its own — which is the reason the two are separate calls. Because the payload is
read with the variant's type, the `F64` arm lands in an XMM register and the
`I64` arm in a general-purpose one without you saying so.

The merge block's parameter is the `match` expression's value. That is the
pattern for any expression whose value depends on which branch ran; with more
variants, chain the comparisons and have every arm jump to the same `done`.

## Calls

```rust
# use blitzgen::ir::builder::FunctionBuilder;
# use blitzgen::ir::types::Type;
# let mut b = FunctionBuilder::new("f", &[Type::I64], &[Type::I64]);
# let x = b.params()[0];
let results = b.call("callee", &[x], &[Type::I64]);
# b.ret(Some(results[0]));
# let _ = b.finalize()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Arguments and results follow the SysV AMD64 ABI: the first six integers in
registers, the first eight floats in XMM, the rest on the stack, all handled for
you. A function whose `conv` is `CallConv::Win64` follows the Windows convention
instead, and `call_with` calls one. The two mix freely in a module, and nothing checks
that a call names the convention its callee has. A callee that is not in the module becomes an undefined symbol for the
linker to resolve.

`tail_call` ends the block with a call that leaves by a jump, at `-O0` too, so a chain of
them takes no stack however long it is. The callee has this function's convention and
returns, its arguments take no more stack than this function's own did, and it may not be
handed the address of a stack slot. Compiling fails where one of the first three does not
hold.

To call the code from the program that compiles it, load the object with
`emit::jit::LoadedCode` instead of linking it. `examples/jit.rs` does.

Pass several functions to `compile_module` to get one object file, and inlining
will consider calls between them.

## Optimization level

`CompileOptions::default()` is `-O1`: inlining, LICM, memory forwarding, dead
store elimination, the loop passes and the vectorizer. `CompileOptions::o0()` turns
them off.

`cpu` says what the processor has past the x86-64 baseline: `CpuFeatures::V2`, `V3`, `native()` or single switches. The
default is the baseline, which runs everywhere. Nothing in the IR changes with it: `count_ones`, `highest_bit`, a shift or
`a & !b` become one instruction where there is one.

Two options are for kernels. `red_zone: false` keeps every frame above RSP, where an interrupt
on the same stack cannot overwrite it. `sse: false` uses no SSE register, and a floating-point
value is then an error. Code and data are reached relative to RIP, so a kernel can be linked
anywhere, as long as it all fits in 2 GiB.

An interrupt handler is a function whose `conv` is `CallConv::Interrupt`. It gives back every
register and returns with `iretq`. Its first parameter, if it has one, is the address of what the
processor pushed (RIP, CS, RFLAGS, RSP and SS), which it may change. The vectors with an error
code need `error_code: true`, and the code is then the second parameter. Both are `I64`. Nothing
can call a handler: put its `global_addr` in the interrupt table. With SSE on, one that calls
something saves all 16 XMM registers.

What cannot be written as IR, such as the switch to 64-bit mode, goes in as machine code:
`ObjectFile::append_code(name, linkage, placement, code, relocations, line)` adds it as a function of
the module.
blitz has no assembler, so the code comes from one (`crates/tinyc/src/assembler.rs` runs `as`).
With such a function, leave `whole_program` off, and what it calls `Linkage::Global`: blitz does
not see that something leads there.

`Function::linkage` and `GlobalInfo::linkage` are `Linkage::Local` for what only this object may
name, as C's `static` has it. A local function that is inlined everywhere is not emitted.

A `Placement` says where a function or a global goes: `Function::placement` and
`GlobalInfo::placement` have the section, if not the usual one, and the least alignment. A
linker script can then put the section where it has to be. `whole_program` keeps a function
that has a section of its own.

A global with `thread_local` set exists once per thread. Its address is `thread_local_addr`, not
`global_addr`: with `TlsModel::LocalExec` when the program defines it, and with `InitialExec`
when a shared library may. Neither works in code that is itself for a shared library.

## When something is wrong

`finalize` reports `NoTerminator`, `BlockAlreadyTerminated`, `TypeMismatch`,
`ArgCountMismatch`, `NoBlocks`, `UndefinedValue` or `UnsealedBlock`, each naming
the block involved.

Past that point, set `BLITZ_VERIFY=1` to check the IR at every pass boundary and
the machine code after branch relaxation; it panics naming the stage that
produced the bad IR. `BLITZ_DEBUG=regalloc` (or `sched`, `licm`, `egraph`,
`split`, `asm`, `stats`, `all`) traces one phase, and `BLITZ_DEBUG_FN=name`
narrows it to a single function.
