"""Prints the source lines a program runs, from its debug info. Runs inside gdb:

    gdb -batch -nx -x tests/lines_hit.py ./prog

Puts a breakpoint on every row of the line table that is for the file `main` is in and on
the instruction after it, and lets each one stop the program once. Prints the lines of the
rows that did, and the calls gdb showed there: `f:3<main:9` is line 3 of `f`, called on
line 9 of `main`. A row that does not start on an instruction is an error.

The calls are followed out to the first that has a stack frame of its own, or with ALL=1
to `main`, each part of the way printed too. So what a build with inlined calls prints is
to be found in what one without them prints under ALL=1. There a place is stopped at
until it has shown nothing new for a while, since later stops can come through other calls.
"""

import bisect
import os

import gdb

ALL = os.environ.get("ALL") == "1"
# Stops in a row at one place that show no new call before it is left alone.
HITS = 64 if ALL else 1
# More than any build inlines, and a bound on what a recursive program prints.
MAX_CALLS = 12


def instruction_starts(addresses):
    """Where the instructions of every function holding one of `addresses` start."""
    starts = set()
    seen = range(0)
    for pc in sorted(addresses):
        if pc in seen:
            continue
        listing = gdb.execute(f"disassemble {pc}", to_string=True).splitlines()
        found = [int(line.replace("=>", "").split()[0], 16) for line in listing[1:-1]]
        starts.update(found)
        seen = range(found[0], found[-1] + 1)
    return sorted(starts)


def call_chains():
    """The calls that led to where the program is, innermost first."""
    chains = set()
    # As they are, and with a function's calls to itself taken for one, since blitz
    # makes a loop of those in tail position.
    chain, folded, last = [], [], None
    frame = gdb.newest_frame()
    while frame is not None and frame.function() is not None:
        line = frame.find_sal().line
        if line == 0:
            break
        call = f"{frame.name()}:{line}"
        chain.append(call)
        if frame.name() != last:
            folded.append(call)
        last = frame.name()
        own_frame = frame.type() != gdb.INLINE_FRAME
        if own_frame:
            seen = [chain, folded] if ALL else [chain]
            chains.update("<".join(calls) for calls in seen if len(calls) <= MAX_CALLS)
        if (own_frame and not ALL) or frame.name() == "main":
            break
        frame = frame.older()
    return chains


def main():
    for setting in ["pagination off", "confirm off", "debuginfod enabled off"]:
        gdb.execute(f"set {setting}")
    table = gdb.lookup_global_symbol("main").symtab
    rows = {}
    for entry in table.linetable():
        if entry.line:
            rows.setdefault(entry.pc, set()).add(entry.line)
    starts = instruction_starts(rows)
    stops = set(rows)
    for pc in rows:
        i = bisect.bisect_left(starts, pc)
        if starts[i : i + 1] != [pc]:
            raise ValueError(f"the row at {pc:#x} is inside an instruction")
        stops.update(starts[i + 1 : i + 2])
    stops = {pc: gdb.Breakpoint(f"*{pc}", internal=True) for pc in stops}
    lines, chains = set(), set()
    stale = dict.fromkeys(stops, 0)
    gdb.execute("run > /dev/null", to_string=True)
    while gdb.selected_inferior().pid:
        pc = gdb.newest_frame().pc()
        lines |= rows.get(pc, set())
        shown = call_chains()
        stale[pc] = stale[pc] + 1 if shown <= chains or not ALL else 0
        chains |= shown
        if stale[pc] >= HITS:
            stops[pc].enabled = False
        gdb.execute("continue", to_string=True)
    print("LINES", *sorted(lines))
    print("CALLS", *sorted(chains))


try:
    main()
except Exception as error:  # gdb would print it and exit 0.
    print(f"NO LINES: {type(error).__name__}: {error}")
