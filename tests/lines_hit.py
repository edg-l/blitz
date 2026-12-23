"""Prints the source lines a program runs, from its line table. Runs inside gdb:

    gdb -batch -nx -x tests/lines_hit.py ./prog

Puts a breakpoint on every row of the table that is for the file `main` is in, lets each one stop the
program once, and prints the lines of those that did. A row that does not start on an
instruction is an error.
"""

import gdb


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
    return starts


def main():
    for setting in ["pagination off", "confirm off", "debuginfod enabled off"]:
        gdb.execute(f"set {setting}")
    table = gdb.decode_line("main")[1][0].symtab
    rows = {}
    for entry in table.linetable():
        if entry.line:
            rows.setdefault(entry.pc, set()).add(entry.line)
    starts = instruction_starts(rows)
    for pc in rows:
        if pc not in starts:
            raise ValueError(f"the row at {pc:#x} is inside an instruction")
        gdb.Breakpoint(f"*{pc}", internal=True, temporary=True)
    hit = set()
    gdb.execute("run > /dev/null", to_string=True)
    while gdb.selected_inferior().pid:
        hit |= rows.get(gdb.newest_frame().pc(), set())
        gdb.execute("continue", to_string=True)
    print("LINES", *sorted(hit))


try:
    main()
except Exception as error:  # gdb would print it and exit 0.
    print(f"NO LINES: {type(error).__name__}: {error}")
