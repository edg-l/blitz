"""Checks a program's unwind tables from every instruction it runs. Runs inside gdb:

    gdb -batch -nx -x tests/unwind_step.py --args ./prog

At each `call` it notes the return address and the registers the callee must keep. At
every instruction until that call returns, the frame gdb unwinds to has to have those
same values, which gdb can only know from `.eh_frame`. Code outside the program itself
(libc) is stepped over.

STEPS limits the instructions run in one program (default 4000). NAKED names the functions
written in assembly, which have no unwind table and are not checked.
"""

import os

import gdb

SAVED = ["rbx", "rbp", "r12", "r13", "r14", "r15"]
LIMIT = int(os.environ.get("STEPS", "4000"))
NAKED = os.environ.get("NAKED", "").split()


def register(frame, name):
    return int(frame.read_register(name)) & (2**64 - 1)


def text_range():
    for line in gdb.execute("info files", to_string=True).splitlines():
        if line.endswith(" is .text"):
            low, _, high = line.split()[:3]
            return int(low, 16), int(high, 16)
    raise gdb.GdbError("no .text section")


def main():
    for setting in ["pagination off", "confirm off", "debuginfod enabled off"]:
        gdb.execute(f"set {setting}")
    gdb.execute("tbreak main")
    gdb.execute("run > /dev/null", to_string=True)
    low, high = text_range()
    arch = gdb.selected_frame().architecture()
    calls = []
    looked_at = 0
    for _ in range(LIMIT):
        if not gdb.selected_inferior().pid:
            break
        frame = gdb.newest_frame()
        pc = frame.pc()
        inst = arch.disassemble(pc)[0]
        if calls and frame.name() not in NAKED:
            looked_at += 1
            caller = frame.older()
            want = calls[-1]
            got = caller and {"pc": caller.pc(), **{r: register(caller, r) for r in SAVED + ["rsp"]}}
            if got != want:
                function = gdb.execute(f"info symbol {pc}", to_string=True).strip()
                wrong = [k for k in want if not got or got[k] != want[k]]
                print(f"UNWIND WRONG at {function}: {inst['asm']}: {' '.join(wrong)}")
                gdb.execute("kill")
                return
        words = inst["asm"].split()
        if words[0] == "ret":
            if not calls:
                break  # Out of main.
            calls.pop()
        elif words[0] == "call":
            if not low <= int(words[1], 16) < high:
                gdb.execute("nexti", to_string=True)
                continue
            after = {"pc": pc + inst["length"], "rsp": register(frame, "rsp")}
            calls.append({**after, **{r: register(frame, r) for r in SAVED}})
        gdb.execute("stepi", to_string=True)
        # A tail call into libc comes back to the caller by itself.
        if calls and not low <= gdb.newest_frame().pc() < high:
            gdb.execute("finish", to_string=True)
            calls.pop()
    print(f"unwind ok, {looked_at} instructions")
    if gdb.selected_inferior().pid:
        gdb.execute("kill")


try:
    main()
except Exception as error:  # gdb would print it and exit 0.
    print(f"UNWIND WRONG: {type(error).__name__}: {error}")
