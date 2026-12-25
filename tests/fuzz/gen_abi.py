#!/usr/bin/env python3
"""Enumerate the argument-passing surface instead of sampling it.

`gen_c.py` samples this space and cannot close it: it emits 7-12 parameter
functions at random and had never once produced an odd number of *stack*
arguments underneath a libc call, which is how a stack-misalignment segfault
survived a corpus of 400 seeds a shape. The space is finite, so it gets walked:

    parameter count 0..25  x  {int, double, mixed, structs}  x  {leaf, calls libc, busy, dots}
                           x  {SysV, ms_abi}  x  {by name, through a pointer, again and again}

Each axis earns its place.

*Count* decides how many arguments land on the stack, and the parity of that
number is what the segfault turned on -- SysV wants ``RSP % 16 == 0`` at a
``call`` and one ``push`` per stack argument leaves an odd count eight out. Pure
integers spill from 7 parameters, pure doubles from 9, and interleaved from 13,
because the two register files are counted separately.

**The ceiling goes well past the register file on purpose.** The first run of
this found two defects and both were at the *top* of a range that stopped at 16
-- a 14-argument call that could not be allocated and 15 parameters that could
not be coloured -- which is the signature of a bound that is hiding something
rather than one that has been reached. 0..25 puts up to 19 integer arguments on
the stack, half again the whole register file.

*Type* decides which file an argument comes from, and interleaving is not the
same test as either pure form: a mixed signature consumes GPRs and SSE registers
at different rates, so it puts an integer on the stack while SSE registers are
still free.

*Structs* are passed in one or two registers of either file, on the stack or through a
pointer, as their size and members say, and one that does not fit the registers left goes
to the stack as a whole while a later argument still gets them. Each program returns a
struct as well, whose address can take the first argument register. The callee reports what
did not arrive through a pointer, and 400 on are the members of the result.

*Leaf or caller* decides whether the callee's own frame has to be aligned, and
the caller variant makes its libc call **before** it checks its parameters. A
parameter in a caller-saved register that the callee does not preserve is
therefore a wrong value here rather than nowhere -- callee-saved preservation is
the one register property `verify.rs` says it does not check.

The *busy* callee keeps more values live than there are registers a call may
overwrite, so it has to use some of those it must give back.

The *dots* callee names one to four of its parameters and takes the others through `...`,
with `va_arg`. SysV only.

*Convention* is the callee's. libc is SysV whatever the callee is, so an `ms_abi`
callee that calls it also has to save what `printf` may overwrite and its own caller
expects back.

*Through a pointer*, the call is in a function that gets the callee's address and then the
arguments, and passes those on. The address is in a register that an argument has to go
to, every argument moves up by one, and with few of them the call is the last thing the
function does.

*Again and again*, the call is in a function that gets the arguments and passes them on
several times, those of each type rotated by six more places each time, and in order at
last. Every value then goes in a register at one call and on the stack at others. Leaves
only, and no structs.

The callee is called from a function that holds integers and doubles across the call
and checks them after it. A register the callee did not give back is a wrong value
there: `printed 103` is the fourth integer, and 200 on are the doubles.

`--split` writes each program as `STEM.callee.c` and `STEM.main.c`, for
`tests/run_abi.sh` to compile with different compilers. One compiler agrees with
itself however wrong its idea of the convention is.

Every program is trivially free of undefined behavior: the arguments are
constants, the doubles hold integral values compared for equality, and nothing
is read before it is written.

**A failing program names the parameter.** The callee returns the 1-based index
of the first argument that did not arrive, main prints that, and the predicted
output is 0. So `printed 7, generator predicted 0` says argument 7, with no
second run and no probe.

Usage:
    python3 gen_abi.py --out-dir DIR [--max-params N] [--only STEM]

Prints one generated filename per line, in enumeration order.
"""

import argparse
import itertools
import os

# Distinct, nonzero, and exactly representable. Distinct so a permutation of the
# arguments cannot go unnoticed; nonzero so a register nothing wrote cannot pass
# by holding a lucky zero; integral so `!=` on a double is exact and no reference
# compiler is entitled to a second answer.
def int_value(i):
    return 1000 + 7 * i


def dbl_value(i):
    v = 100 + 3 * i
    return -v if i % 2 else v


# Every way the conventions class a struct: whole and broken eightbytes, one or two of them,
# integers, floats and both, in one eightbyte and apart, nested, a union, too large, and
# without padding, whose members are out of line in one and in line in the other.
STRUCTS = {
    "tiny": ("char a, b, c;", ["a", "b", "c"]),
    "both": ("long a; double b;", ["a", "b"]),
    "doubles": ("double a, b;", ["a", "b"]),
    "five": ("int a[5];", [f"a[{i}]" for i in range(5)]),
    "floats": ("float a, b, c;", ["a", "b", "c"]),
    "packed": ("float a; int b;", ["a", "b"]),
    "big": ("long a, b; double c;", ["a", "b", "c"]),
    "swapped": ("double a; char b;", ["a", "b"]),
    "one": ("float a;", ["a"]),
    "ints": ("int a, b, c;", ["a", "b", "c"]),
    "nested": ("struct packed a; struct one b[2];", ["a.a", "a.b", "b[0].a", "b[1].a"]),
    "shared": ("union { double a; int b; };", ["b"]),
    "bits": ("int a : 9, b : 11; unsigned c : 12; double d;", ["a", "b", "c", "d"]),
    "word": ("short a; char b[5];", ["a"] + [f"b[{i}]" for i in range(5)]),
    "unaligned": ("char a; int b; short c;", ["a", "b", "c"]),
    "trimmed": ("long a; int b;", ["a", "b"]),
}
# These hold an integer of 128 bits, which starts at a multiple of 16 on the stack.
WIDE_STRUCTS = {
    "alone": ("__int128 a;", ["a"]),
    "beside": ("char a; __int128 b;", ["a", "b"]),
}
WIDE_ROW = ["int", "__int128", "struct alone", "double", "struct beside", "int", "__int128", "struct trimmed", "struct big"]
WITHOUT_PADDING = ("unaligned", "trimmed")

# A kind of structs is where in the row of types its parameters start.
STRUCT_KINDS = {"structs0": 0, "structs1": 5, "structs2": 10, "wide0": 0, "wide1": 4}
KINDS = ("int", "double", "mixed", *STRUCT_KINDS)
VARIANTS = ("leaf", "call", "busy", "dots")
CONVENTIONS = {"": "", "_ms": "ms_abi"}
WAYS = {"": "name", "_ptr": "pointer", "_again": "again"}

# How many integers and doubles the busy callee computes with at once, and for how many
# rounds. The caller holds HELD_INTS and HELD_DOUBLES values across the call: as many as
# reach it in registers.
BUSY = 12
BUSY_ROUNDS = 5
HELD_INTS = 6
HELD_DOUBLES = 8


def is_wide(kind):
    return kind.startswith("wide")


def param_types(kind, n):
    if kind == "int":
        return ["int"] * n
    if kind == "double":
        return ["double"] * n
    if is_wide(kind):
        return [WIDE_ROW[(STRUCT_KINDS[kind] + 2 * n + i) % len(WIDE_ROW)] for i in range(n)]
    if kind in STRUCT_KINDS:
        row = [f"struct {name}" for name in STRUCTS]
        row[4:4], row[9:9] = ["int"], ["double"]
        return [row[(STRUCT_KINDS[kind] + 3 * n + i) % len(row)] for i in range(n)]
    return ["int" if i % 2 == 0 else "double" for i in range(n)]


def signature(kind, n, variant):
    """The types a declaration of the callee lists."""
    tys = param_types(kind, n)
    if variant == "dots":
        tys = tys[: 1 + n % 4] + ["..."]
    return ["int*"] * (kind in STRUCT_KINDS) + tys


def result_type(kind, n):
    if is_wide(kind):
        return ["__int128", "struct alone", "struct beside"][(STRUCT_KINDS[kind] + n) % 3]
    names = list(STRUCTS)
    return f"struct {names[(STRUCT_KINDS[kind] + n) % len(names)]}" if kind in STRUCT_KINDS else "int"


def members(ty, i):
    """The members of parameter `i` of the struct type `ty`, and the value of each."""
    names = (STRUCTS | WIDE_STRUCTS)[ty.removeprefix("struct ")][1]
    return [(name, 1 + (5 * i + k) % 120) for k, name in enumerate(names)]


def fill(ty, name, i):
    """Statements that make `name` the value parameter `i` has."""
    if not ty.startswith("struct "):
        return [f"    {ty} {name} = {literal(ty, i)};"]
    return [f"    {ty} {name};"] + [f"    {name}.{m} = {v};" for m, v in members(ty, i)]


def differs(ty, name, i):
    """Whether `name` is not the value parameter `i` has."""
    if not ty.startswith("struct "):
        return f"{name} != {literal(ty, i)}"
    return " || ".join(f"{name}.{m} != {v}" for m, v in members(ty, i))


def definitions(kind):
    if kind not in STRUCT_KINDS:
        return []
    marks = {name: " __attribute__((packed))" for name in WITHOUT_PADDING}
    return [f"struct {name} {{ {body} }}{marks.get(name, '')};" for name, body in order_structs(kind)]


def order_structs(kind):
    """The structs and their members, a nested one after those it holds."""
    structs = STRUCTS | WIDE_STRUCTS if is_wide(kind) else STRUCTS
    bodies = [(name, body) for name, (body, _) in structs.items()]
    return sorted(bodies, key=lambda item: "struct " in item[1])


# The value of the result of a function that returns a struct, as a parameter's number.
RESULT = 77


def literal(ty, i):
    if ty == "__int128":
        return f"((__int128){abs(dbl_value(i))} << 64 | {int_value(i)})"
    return f"{int_value(i)}" if ty == "int" else f"{float(dbl_value(i)):.1f}"


def busy_body(seed, fail):
    """Two rows of values, each made from its neighbour round after round, and a check of
    both sums, whose failure `{fail}` reports. Returns the statements, given what `seed`
    starts as."""
    ints = [3 + i for i in range(BUSY)]
    doubles = [1.0 + i for i in range(BUSY)]
    lines = [f"    unsigned int seed = {seed};"]
    lines += [f"    unsigned int i{k} = seed + {v};" for k, v in enumerate(ints)]
    lines += [f"    double d{k} = seed + {v};" for k, v in enumerate(doubles)]
    lines += [f"    for (int round = 0; round < {BUSY_ROUNDS}; round = round + 1) {{"]
    lines += [f"        i{k} = i{k} * 5 + i{(k + 1) % BUSY};" for k in range(BUSY)]
    lines += [f"        d{k} = d{k} * 0.5 + d{(k + 1) % BUSY};" for k in range(BUSY)]
    lines += ["    }"]
    for _ in range(BUSY_ROUNDS):
        for k in range(BUSY):
            ints[k] = (ints[k] * 5 + ints[(k + 1) % BUSY]) % 2**32
            doubles[k] = doubles[k] * 0.5 + doubles[(k + 1) % BUSY]
    int_sum = " + ".join(f"i{k}" for k in range(BUSY))
    double_sum = " + ".join(f"d{k}" for k in range(BUSY))
    lines += [
        f"    if ({int_sum} != {sum(ints) % 2**32}u) {{ {fail(301)} }}",
        f"    if ({double_sum} != {sum(doubles)!r}) {{ {fail(302)} }}",
    ]
    return lines


def callee_source(kind, n, variant, attribute):
    tys = param_types(kind, n)
    ret = result_type(kind, n)
    by_struct = kind in STRUCT_KINDS
    params = ["int* wrong"] * by_struct + [f"{ty} p{i}" for i, ty in enumerate(tys)]
    unnamed = []
    if variant == "dots":
        named = len(signature(kind, n, variant)) - 1
        unnamed = list(enumerate(tys))[named - by_struct :]
        last = params[named - 1].split()[-1]
        params[named:] = ["..."]
    lines = ["extern int printf(char* fmt, ...);", *definitions(kind), ""]
    lines.append(f"__attribute__(({attribute})) {ret} callee({', '.join(params) or 'void'}) {{")
    if by_struct:
        lines += fill(ret, "result", RESULT)
    if variant == "dots":
        lines += ["    __builtin_va_list list;", f"    __builtin_va_start(list, {last});"]
        lines += [f"    {ty} p{i} = __builtin_va_arg(list, {ty});" for i, ty in unnamed]
        lines += ["    __builtin_va_end(list);"]

    def fail(code):
        return f"*wrong = {code}; return result;" if by_struct else f"return {code};"

    if variant == "call":
        # Before the checks, not after: the call clobbers every caller-saved
        # register, so a parameter the callee failed to preserve across it is
        # caught here.
        lines.append(f'    printf("%d\\n", {n});')
    if variant == "busy":
        # Zero, which only the caller knows.
        seed = "*wrong" if by_struct else "0"
        if tys and not by_struct:
            seed = "p0 - " + str(int(float(literal(tys[0], 0))))
        lines += busy_body(seed, fail)
    for i, ty in enumerate(tys):
        lines.append(f"    if ({differs(ty, f'p{i}', i)}) {{ {fail(i + 1)} }}")
        if ty.startswith("struct "):
            # A struct that was passed is the callee's to change, and the caller's stays.
            lines += [f"    p{i}.{m} = 0;" for m, _ in members(ty, i)]
    return lines + [f"    return {'result' if by_struct else '0'};", "}"]


def through_source(ret, tys, listed, convention):
    """The function that calls what its first argument points to."""
    pointer = f"__attribute__(({convention})) *f" if convention else "*f"
    params = "".join(f", {ty} p{i}" for i, ty in enumerate(tys))
    args = ", ".join(f"p{i}" for i in range(len(tys)))
    return [
        f"__attribute__((noinline)) {ret} through({ret} ({pointer})({', '.join(listed) or 'void'}){params}) {{",
        f"    return f({args});",
        "}",
        "",
    ]


def is_repeatable(kind, n, variant):
    """Whether rotating the arguments of each type changes the first."""
    return variant == "leaf" and n >= (4 if kind == "mixed" else 2) and kind not in STRUCT_KINDS


def again_source(ret, tys):
    """The function that calls the callee with its arguments rotated and then as they are."""
    params = ", ".join(f"{ty} p{i}" for i, ty in enumerate(tys))
    places = {ty: [i for i, t in enumerate(tys) if t == ty] for ty in tys}
    first = len(places[tys[0]])
    calls = []
    for shift in range(6, first, 6) or [first // 2]:
        rotated = list(range(len(tys)))
        for own in places.values():
            for k, place in enumerate(own):
                rotated[place] = own[(k + shift) % len(own)]
        # The callee reports the first argument that is not the one it expects.
        args = ", ".join(f"p{i}" for i in rotated)
        calls.append(f"    if (callee({args}) != 1) {{ return {600 + shift}; }}")
    return [
        f"__attribute__((noinline)) {ret} again({params}) {{",
        *calls,
        f"    return callee({', '.join(f'p{i}' for i in range(len(tys)))});",
        "}",
        "",
    ]


def caller_source(kind, n, variant, convention, way):
    tys = param_types(kind, n)
    ret = result_type(kind, n)
    by_struct = kind in STRUCT_KINDS
    args = [literal(ty, i) for i, ty in enumerate(tys)]
    if by_struct:
        args = [f"v{i}" for i in range(n)]
    args = ", ".join(["&wrong"] * by_struct + args)
    held = [f"int a{i}" for i in range(HELD_INTS)]
    held += [f"double x{i}" for i in range(HELD_DOUBLES)]
    call = f"callee({args})"
    if way == "again":
        call = f"again({args})"
    if way == "pointer":
        call = f"through({', '.join(filter(None, ['callee', args]))})"
    passed = ["int*"] * by_struct + tys
    listed = signature(kind, n, variant)
    lines = []
    if way == "pointer":
        lines = through_source(ret, passed, listed, convention)
    if way == "again":
        lines = again_source(ret, tys)
    lines += [
        f"__attribute__((noinline)) int hold({', '.join(held)}) {{",
    ]
    if by_struct:
        for i, ty in enumerate(tys):
            lines += fill(ty, f"v{i}", i)
        lines += ["    int wrong = 0;", f"    {ret} r = {call};"]
        lines += ["    if (probe_lost != 0) { return probe_lost; }"]
        lines += ["    if (wrong != 0) { return wrong; }"]
        if ret.startswith("struct "):
            for k, (m, v) in enumerate(members(ret, RESULT)):
                lines.append(f"    if (r.{m} != {v}) {{ return {400 + k}; }}")
        else:
            lines.append(f"    if ({differs(ret, 'r', RESULT)}) {{ return 400; }}")
        for i, ty in enumerate(tys):
            lines.append(f"    if ({differs(ty, f'v{i}', i)}) {{ return {500 + i}; }}")
    else:
        lines += [f"    int r = {call};", "    if (r != 0) { return r; }"]
    for i in range(HELD_INTS):
        lines.append(f"    if (a{i} != {31 + i}) {{ return {100 + i}; }}")
    for i in range(HELD_DOUBLES):
        lines.append(f"    if (x{i} != {51 + i}.5) {{ return {200 + i}; }}")
    values = [str(31 + i) for i in range(HELD_INTS)]
    values += [f"{51 + i}.5" for i in range(HELD_DOUBLES)]
    return lines + [
        "    return 0;",
        "}",
        "",
        "int main() {",
        f"    int r = hold({', '.join(values)});",
        '    printf("%d\\n", r);',
        "    return 0;",
        "}",
    ]


def header(kind, n, variant, convention, way):
    out = [str(n), "0"] if variant == "call" else ["0"]
    does = {
        "leaf": "is a leaf",
        "call": "calls printf",
        "busy": "needs many registers",
        "dots": "takes `...`",
    }
    called = {
        "name": "by its name",
        "pointer": "through a pointer",
        "again": "again and again, first with its arguments rotated",
    }
    lines = ["// EXIT: 0"]
    lines += [f"// OUTPUT: {o}" for o in out]
    return lines + [
        "// GENERATED by tests/fuzz/gen_abi.py -- do not edit by hand.",
        "//",
        f"// {n} {kind} parameter(s), callee {does[variant]}{' and is ms_abi' if convention else ''}.",
        f"// It is called {called[way]}.",
        "// The callee returns the 1-based index of the first argument that did",
        "// not arrive intact, or reports it, so a failure names the argument.",
        "//",
        "// Free of undefined behavior by construction: every argument is a",
        "// constant, the doubles hold exact values, and nothing is read",
        "// before it is written.",
        "",
    ]


def program(kind, n, variant, convention, way):
    """The program's callee and the rest of it, which declares the callee."""
    # Without noinline, -O1 inlines the callee and the calling convention is
    # never exercised -- the whole enumeration would pass on a broken ABI.
    attribute = ", ".join(filter(None, ["noinline", convention]))
    callee = callee_source(kind, n, variant, attribute)
    prototype = next(line for line in callee if " callee(" in line).replace(" {", ";")
    main = ["extern int printf(char* fmt, ...);"]
    if kind in STRUCT_KINDS:
        # tests/abi/probe.S writes the register it lost here, the result being a struct.
        main += ["int probe_lost;", "//STRUCTS"]
    main += [prototype, ""] + caller_source(kind, n, variant, convention, way)
    return header(kind, n, variant, convention, way), callee, main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--max-params",
        type=int,
        default=25,
        help="highest parameter count to emit (default 25: comfortably past the "
        "register file in every type kind, because the first two defects this "
        "found were both at the top of a range that stopped at 16)",
    )
    ap.add_argument("--split", action="store_true", help="two files a program")
    ap.add_argument("--only", help="emit just this stem, e.g. abi_n07_int_call")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for n in range(args.max_params + 1):
        for kind in KINDS:
            # A mixed signature needs one of each to be mixed at all.
            if kind == "mixed" and n < 2:
                continue
            for variant, suffix, way in itertools.product(VARIANTS, CONVENTIONS, WAYS):
                # It needs a parameter with a name.
                if variant == "dots" and (suffix or n == 0 and kind not in STRUCT_KINDS):
                    continue
                # tinyc passes 128 bits by the System V convention only.
                if is_wide(kind) and suffix:
                    continue
                if way == "_again" and not is_repeatable(kind, n, variant):
                    continue
                stem = f"abi_n{n:02d}_{kind}_{variant}{suffix}{way}"
                if args.only and stem != args.only:
                    continue
                head, callee, main = program(
                    kind, n, variant, CONVENTIONS[suffix], WAYS[way]
                )
                structs = definitions(kind)
                whole = [line for line in main if line != "//STRUCTS"]
                parts = {"": head + callee + [""] + whole}
                main = [s for line in main for s in (structs if line == "//STRUCTS" else [line])]
                if args.split:
                    parts = {".callee": callee, ".main": head + main}
                for part, lines in parts.items():
                    with open(os.path.join(args.out_dir, f"{stem}{part}.c"), "w") as f:
                        f.write("\n".join(lines) + "\n")
                print(stem)


if __name__ == "__main__":
    main()
