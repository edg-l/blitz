"""Checks a program's unwind tables from every instruction it runs. Runs inside gdb:

    gdb -batch -nx -x tests/unwind_step.py --args ./prog

At each `call` it notes the return address and the registers the callee must keep. At
every instruction until that call returns, the frame gdb unwinds to has to have those
same values, which gdb can only know from `.eh_frame`. Code outside the program itself
(libc) is stepped over.

A function with the attribute `interrupt` is noted at its first instruction instead, from the
words the processor would have pushed, and has to keep every register.

STEPS limits the instructions run in one program (default 4000). SOURCE is the C file, for
those functions and the `naked` ones, which have no unwind table and are not checked.
"""

import os
import re

import gdb

SAVED = ["rbx", "rbp", "r12", "r13", "r14", "r15"]
EVERY = SAVED + ["rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"]
LIMIT = int(os.environ.get("STEPS", "4000"))


def with_attribute(attribute):
    """The parameters of each function the program defines with `attribute`, by its name."""
    with open(os.environ["SOURCE"]) as source:
        pattern = rf"^__attribute__\(\({attribute}\)\).*?(\w+)\((.*)\) *{{"
        return dict(re.findall(pattern, source.read(), re.MULTILINE))


NAKED = with_attribute("naked")
INTERRUPT = with_attribute("interrupt")


def register(frame, name):
    return int(frame.read_register(name)) & (2**64 - 1)


def interrupted(frame):
    """What the handler `frame` has just been entered in has to give back."""
    rsp = register(frame, "rsp")
    # A second parameter is the error code, which is on top.
    pushed = rsp + 8 * INTERRUPT[frame.name()].count(",")
    words = gdb.selected_inferior().read_memory(pushed, 32).cast("Q")
    return {"pc": words[0], "rsp": words[3], **{r: register(frame, r) for r in EVERY}}


def target(frame, operand):
    """The address that a call with this operand goes to: `0x401000 <f>` or `*%rcx`."""
    if operand.startswith("*%"):
        return register(frame, operand[2:])
    return int(operand, 16)


def own_sections():
    """The address ranges of the program's sections, except for the linker's own code. A
    line of a library's section ends in the library's name."""
    ranges = []
    for line in gdb.execute("info files", to_string=True).splitlines():
        words = line.split()
        if len(words) == 5 and words[3] == "is" and not words[4].startswith((".plt", ".init", ".fini")):
            ranges.append(range(int(words[0], 16), int(words[2], 16)))
    return ranges


def main():
    for setting in ["pagination off", "confirm off", "debuginfod enabled off"]:
        gdb.execute(f"set {setting}")
    gdb.execute("tbreak main")
    gdb.execute("run > /dev/null", to_string=True)
    sections = own_sections()

    def is_own(address):
        return any(address in section for section in sections)

    arch = gdb.selected_frame().architecture()
    calls = []
    looked_at = 0
    for _ in range(LIMIT):
        if not gdb.selected_inferior().pid:
            break
        frame = gdb.newest_frame()
        pc = frame.pc()
        inst = arch.disassemble(pc)[0]
        # No offset into the function.
        is_entry = gdb.execute(f"info symbol {pc}", to_string=True).startswith(f"{frame.name()} in ")
        if frame.name() in INTERRUPT and is_entry:
            calls.append(interrupted(frame))
        if calls and frame.name() not in NAKED:
            looked_at += 1
            caller = frame.older()
            want = calls[-1]
            got = caller and {"pc": caller.pc(), **{r: register(caller, r) for r in want if r != "pc"}}
            if got != want:
                function = gdb.execute(f"info symbol {pc}", to_string=True).strip()
                wrong = [k for k in want if not got or got[k] != want[k]]
                print(f"UNWIND WRONG at {function}: {inst['asm']}: {' '.join(wrong)}")
                gdb.execute("kill")
                return
        words = inst["asm"].split()
        if words[0] in ("ret", "iretq"):
            if not calls:
                break  # Out of main.
            calls.pop()
        elif words[0] == "call":
            if not is_own(target(frame, words[1])):
                gdb.execute("nexti", to_string=True)
                continue
            after = {"pc": pc + inst["length"], "rsp": register(frame, "rsp")}
            calls.append({**after, **{r: register(frame, r) for r in SAVED}})
        gdb.execute("stepi", to_string=True)
        # A tail call into libc comes back to the caller by itself.
        if calls and not is_own(gdb.newest_frame().pc()):
            gdb.execute("finish", to_string=True)
            calls.pop()
    print(f"unwind ok, {looked_at} instructions")
    if gdb.selected_inferior().pid:
        gdb.execute("kill")


try:
    main()
except Exception as error:  # gdb would print it and exit 0.
    print(f"UNWIND WRONG: {type(error).__name__}: {error}")
