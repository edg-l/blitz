#!/usr/bin/env python3
"""Enumerate the argument-passing surface instead of sampling it.

`gen_c.py` samples this space and cannot close it: it emits 7-12 parameter
functions at random and had never once produced an odd number of *stack*
arguments underneath a libc call, which is how a stack-misalignment segfault
survived a corpus of 400 seeds a shape. The space is finite, so it gets walked:

    parameter count 0..25  x  {int, double, mixed}  x  {leaf, calls libc, busy}
                           x  {SysV, ms_abi}  x  {by name, through a pointer}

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

*Leaf or caller* decides whether the callee's own frame has to be aligned, and
the caller variant makes its libc call **before** it checks its parameters. A
parameter in a caller-saved register that the callee does not preserve is
therefore a wrong value here rather than nowhere -- callee-saved preservation is
the one register property `verify.rs` says it does not check.

The *busy* callee keeps more values live than there are registers a call may
overwrite, so it has to use some of those it must give back.

*Convention* is the callee's. libc is SysV whatever the callee is, so an `ms_abi`
callee that calls it also has to save what `printf` may overwrite and its own caller
expects back.

*Through a pointer*, the call is in a function that gets the callee's address and then the
arguments, and passes those on. The address is in a register that an argument has to go
to, every argument moves up by one, and with few of them the call is the last thing the
function does.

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


KINDS = ("int", "double", "mixed")
VARIANTS = ("leaf", "call", "busy")
CONVENTIONS = {"": "", "_ms": "ms_abi"}
WAYS = {"": False, "_ptr": True}

# How many integers and doubles the busy callee computes with at once, and for how many
# rounds. The caller holds HELD_INTS and HELD_DOUBLES values across the call: as many as
# reach it in registers.
BUSY = 12
BUSY_ROUNDS = 5
HELD_INTS = 6
HELD_DOUBLES = 8


def param_types(kind, n):
    if kind == "int":
        return ["int"] * n
    if kind == "double":
        return ["double"] * n
    return ["int" if i % 2 == 0 else "double" for i in range(n)]


def literal(ty, i):
    return f"{int_value(i)}" if ty == "int" else f"{float(dbl_value(i)):.1f}"


def busy_body(seed):
    """Two rows of values, each made from its neighbour round after round, and a check of
    both sums. Returns the statements, given the statement that sets `seed`."""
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
        f"    if ({int_sum} != {sum(ints) % 2**32}u) {{ return 301; }}",
        f"    if ({double_sum} != {sum(doubles)!r}) {{ return 302; }}",
    ]
    return lines


def callee_source(kind, n, variant, attribute):
    tys = param_types(kind, n)
    params = ", ".join(f"{ty} p{i}" for i, ty in enumerate(tys)) or "void"
    lines = ["extern int printf(char* fmt, ...);", ""]
    lines.append(f"__attribute__(({attribute})) int callee({params}) {{")
    if variant == "call":
        # Before the checks, not after: the call clobbers every caller-saved
        # register, so a parameter the callee failed to preserve across it is
        # caught here.
        lines.append(f'    printf("%d\\n", {n});')
    if variant == "busy":
        # Zero, which only the caller knows.
        lines += busy_body("p0 - " + str(int(float(literal(tys[0], 0)))) if tys else "0")
    for i, ty in enumerate(tys):
        lines.append(f"    if (p{i} != {literal(ty, i)}) {{ return {i + 1}; }}")
    return lines + ["    return 0;", "}"]


def through_source(tys, convention):
    """The function that calls what its first argument points to."""
    pointer = f"__attribute__(({convention})) *f" if convention else "*f"
    params = "".join(f", {ty} p{i}" for i, ty in enumerate(tys))
    args = ", ".join(f"p{i}" for i in range(len(tys)))
    return [
        f"__attribute__((noinline)) int through(int ({pointer})({', '.join(tys) or 'void'}){params}) {{",
        f"    return f({args});",
        "}",
        "",
    ]


def caller_source(kind, n, convention, by_pointer):
    tys = param_types(kind, n)
    args = ", ".join(literal(ty, i) for i, ty in enumerate(tys))
    held = [f"int a{i}" for i in range(HELD_INTS)]
    held += [f"double x{i}" for i in range(HELD_DOUBLES)]
    call = f"callee({args})"
    if by_pointer:
        call = f"through({', '.join(filter(None, ['callee', args]))})"
    lines = through_source(tys, convention) if by_pointer else []
    lines += [
        f"__attribute__((noinline)) int hold({', '.join(held)}) {{",
        f"    int r = {call};",
        "    if (r != 0) { return r; }",
    ]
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


def header(kind, n, variant, convention, by_pointer):
    out = [str(n), "0"] if variant == "call" else ["0"]
    does = {"leaf": "is a leaf", "call": "calls printf", "busy": "needs many registers"}
    lines = ["// EXIT: 0"]
    lines += [f"// OUTPUT: {o}" for o in out]
    return lines + [
        "// GENERATED by tests/fuzz/gen_abi.py -- do not edit by hand.",
        "//",
        f"// {n} {kind} parameter(s), callee {does[variant]}{' and is ms_abi' if convention else ''}.",
        f"// It is called {'through a pointer' if by_pointer else 'by its name'}.",
        "// The callee returns the 1-based index of the first argument that did",
        "// not arrive intact, so a failure names the argument.",
        "//",
        "// Free of undefined behavior by construction: every argument is a",
        "// constant, the doubles hold exact values, and nothing is read",
        "// before it is written.",
        "",
    ]


def program(kind, n, variant, convention, by_pointer):
    """The program's callee and the rest of it, which declares the callee."""
    # Without noinline, -O1 inlines the callee and the calling convention is
    # never exercised -- the whole enumeration would pass on a broken ABI.
    attribute = ", ".join(filter(None, ["noinline", convention]))
    callee = callee_source(kind, n, variant, attribute)
    prototype = next(line for line in callee if " callee(" in line).replace(" {", ";")
    main = ["extern int printf(char* fmt, ...);", prototype, ""] + caller_source(
        kind, n, convention, by_pointer
    )
    return header(kind, n, variant, convention, by_pointer), callee, main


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
                stem = f"abi_n{n:02d}_{kind}_{variant}{suffix}{way}"
                if args.only and stem != args.only:
                    continue
                head, callee, main = program(
                    kind, n, variant, CONVENTIONS[suffix], WAYS[way]
                )
                parts = {"": head + callee + [""] + main}
                if args.split:
                    parts = {".callee": callee, ".main": head + main}
                for part, lines in parts.items():
                    with open(os.path.join(args.out_dir, f"{stem}{part}.c"), "w") as f:
                        f.write("\n".join(lines) + "\n")
                print(stem)


if __name__ == "__main__":
    main()
