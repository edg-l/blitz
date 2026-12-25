"""Prints the variables of a program while it runs, from its debug info. Runs inside gdb:

    HITS=8 EVERY=0 gdb -batch -nx -x tests/variables_seen.py ./prog

Stops at each row of the line table of the file `main` is in, or with EVERY=1 at each
instruction, the first HITS times it is reached. Prints a JSON object per stop: the
function, the line, and the type and value of each variable in scope there, by name.
The addresses in pointers are left out, and what they point at is printed instead.
"""

import json
import os
import re
import sys

import gdb

HITS = int(os.environ.get("HITS", "8"))
EVERY = os.environ.get("EVERY") == "1"
MAX_ELEMENTS = 64
# How far below a frame an address is still one of the stack.
STACK_REACH = 1 << 20


def text(value, lowest, follow=True):
    """A value without the addresses in it, which no two builds agree on. The frame it is
    from starts at `lowest`."""
    ty = value.type.strip_typedefs()
    if ty.code == gdb.TYPE_CODE_STRUCT:
        fields = (f"{field.name}={text(value[field], lowest, follow)}" for field in ty.fields())
        return "{" + " ".join(fields) + "}"
    if ty.code == gdb.TYPE_CODE_ARRAY:
        last = min(ty.range()[1], MAX_ELEMENTS - 1)
        return "[" + " ".join(text(value[i], lowest, follow) for i in range(last + 1)) + "]"
    if is_enum(ty):
        return str(int(value))
    if ty.code == gdb.TYPE_CODE_FUNC:
        named = gdb.block_for_pc(int(value.address))
        return named.function.name if named and named.function else "function"
    if ty.code != gdb.TYPE_CODE_PTR:
        return value.format_string(symbols=False)
    if int(value) == 0:
        return "null"
    if 0 < lowest - int(value) < STACK_REACH:
        return "a frame that is gone"
    if not follow or ty.target().strip_typedefs().code == gdb.TYPE_CODE_VOID:
        return "pointer"
    try:
        return "&" + text(value.dereference(), lowest, follow=False)
    except gdb.MemoryError:
        return "bad pointer"


def kind(ty):
    """A type by what it is and not by the names a `typedef` or an `enum` gives it. Those
    and `const` tinyc does not describe."""
    ty = ty.strip_typedefs()
    if ty.code == gdb.TYPE_CODE_ARRAY:
        return f"{kind(ty.target())} [{ty.range()[1] + 1}]"
    if ty.code == gdb.TYPE_CODE_PTR:
        return f"{kind(ty.target())} *"
    if ty.code == gdb.TYPE_CODE_FUNC:
        return f"{kind(ty.target())} ({', '.join(kind(field.type) for field in ty.fields())})"
    return "enum" if is_enum(ty) else str(ty).removeprefix("const ")


def is_enum(ty):
    return ty.code == gdb.TYPE_CODE_ENUM


def in_scope(frame, line):
    """The variables a debugger shows in `frame`, those declared from `line` on left out."""
    found = {}
    # A function that calls none can keep variables below the stack pointer.
    lowest = int(gdb.parse_and_eval("$rsp"))
    block = frame.block()
    while block is not None:
        for symbol in block:
            if not symbol.is_variable and not symbol.is_argument:
                continue
            if block.is_global and symbol.symtab.filename != frame.find_sal().symtab.filename:
                continue
            value = symbol.value(frame)
            if value.is_optimized_out:
                continue
            # One that is `static` is not in the frame.
            if symbol.needs_frame and value.address is not None:
                lowest = min(lowest, int(value.address))
            early = not block.is_global and not symbol.is_argument and symbol.line >= line
            if symbol.name not in found and not early:
                found[symbol.name] = value
        block = block.superblock
    return {name: f"{kind(value.type)} {text(value, lowest)}" for name, value in found.items()}


def statements(table):
    """The addresses where a debugger stops for a line. Only gdb's own dump of the table
    says which rows are for that."""
    dump = gdb.execute(f"maint info line-table {re.escape(table.filename)}$", to_string=True)
    # INDEX LINE REL-ADDRESS UNREL-ADDRESS IS-STMT ...
    row = re.compile(r"^\d+ +([1-9]\d*) +0x[0-9a-f]+ +(0x[0-9a-f]+) +Y", re.MULTILINE)
    return {int(address, 16) for _, address in row.findall(dump)}


def main():
    for setting in ["pagination off", "confirm off", "debuginfod enabled off"]:
        gdb.execute(f"set {setting}")
    table = gdb.lookup_global_symbol("main").symtab
    # A function's parameters are in place once it is past the line it starts on.
    opening = {}
    stops = statements(table)
    if not stops:
        raise ValueError("no rows in the line table")
    if EVERY:
        for pc in list(stops):
            listing = gdb.execute(f"disassemble {pc}", to_string=True).splitlines()
            stops.update(int(line.split()[0], 16) for line in listing[1:-1])
    breakpoints = {pc: gdb.Breakpoint(f"*{pc}", internal=True) for pc in stops}
    gdb.execute("run > /dev/null", to_string=True)
    seen = set()
    while gdb.selected_inferior().pid:
        frame = gdb.newest_frame()
        line, function = frame.find_sal().line, frame.name()
        start = frame.function().value().address
        if start not in opening:
            opening[start] = gdb.find_pc_line(int(start)).line
        if line > opening[start]:
            state = {"at": f"{function}:{line}", "variables": in_scope(frame, line)}
            print_once(json.dumps(state), seen)
        hit = breakpoints[frame.pc()]
        if hit.hit_count >= HITS:
            hit.enabled = False
        gdb.execute("continue", to_string=True)
    print("END")


def print_once(line, seen):
    if EVERY or line not in seen:
        seen.add(line)
        print(line)


try:
    main()
except Exception as error:  # gdb would print it and exit 0.
    print(f"FAILED: {type(error).__name__}: {error}")
sys.stdout.flush()
