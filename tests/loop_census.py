#!/usr/bin/env python3
"""What the innermost loops of each program's `main` spend instructions on.

Usage: python3 tests/loop_census.py <tinyc> <program.c>...
       python3 tests/loop_census.py target/checked/tinyc tests/lit/live/*.c

An innermost loop is the address range of a backward branch, from its target to
the branch, that holds no other backward branch's range. Each instruction in one
is counted once per loop it sits in, and sorted into the kinds below; the rest
are the loop's real work and are only totalled.

  spill     a load or store at `[rsp+disp]` with no index: a spill or reload,
            or a fixed-offset access to a local, so an upper bound on spills
  copy32    a 32-bit register-to-register `mov`: a copy, or a zero extension
            of an index the address then uses at 64 bits
  copy64    a 64-bit register-to-register `mov`
  movsxd    an index sign-extended for an address
  imul-imm  a multiply by a constant, which a stepped value could replace
  lea-frame a frame address `lea [rsp+disp]` recomputed per iteration
  zero      a register zeroed by `xor r, r` inside the loop

Static counts, not cycles: an instruction in a loop that runs once counts the
same as one in the hottest loop. Read it to rank kinds of overhead, then time
the kernels a fix touches with `compare_perf.sh`.
"""

import collections
import re
import subprocess
import sys

LINE = re.compile(r"^\s*([0-9a-f]+):\t[^\t]*\t(\S+)\s*(.*)$")
REG32 = r"(?:e[a-z]{2}|r\d+d)"
REG64 = r"(?:r[a-z]{2}|r\d+)"


def classify(mn, ops):
    if mn == "mov" and re.fullmatch(f"{REG32},{REG32}", ops):
        return "copy32"
    if mn == "mov" and re.fullmatch(f"{REG64},{REG64}", ops):
        return "copy64"
    if mn == "movsxd":
        return "movsxd"
    if mn == "imul" and re.search(r",(?:0x[0-9a-f]+|\d+)$", ops):
        return "imul-imm"
    if mn == "lea" and re.fullmatch(r"\w+,\[rsp(?:\+0x[0-9a-f]+)?\]", ops):
        return "lea-frame"
    if mn == "xor" and len(set(ops.split(","))) == 1:
        return "zero"
    if re.search(r"PTR \[rsp(?:\+0x[0-9a-f]+)?\]", ops):
        return "spill"
    return None


def main_instructions(tinyc, path):
    out = subprocess.run(
        [tinyc, "--emit-asm", path, "-o", "/dev/null"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    body = out.split("# main", 1)[-1]
    insts = []
    for line in body.splitlines():
        m = LINE.match(line)
        if m:
            insts.append((int(m.group(1), 16), m.group(2), m.group(3)))
    return insts


def innermost_loops(insts):
    backs = [
        (int(ops, 16), addr)
        for addr, mn, ops in insts
        if mn.startswith("j") and re.fullmatch(r"0x[0-9a-f]+", ops) and int(ops, 16) <= addr
    ]
    return [
        b
        for b in backs
        if not any(o != b and b[0] <= o[0] and o[1] <= b[1] for o in backs)
    ]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tinyc = sys.argv[1]
    total = collections.Counter()
    grand = 0
    for path in sys.argv[2:]:
        insts = main_instructions(tinyc, path)
        kinds = collections.Counter()
        n = 0
        for lo, hi in innermost_loops(insts):
            for addr, mn, ops in insts:
                if lo <= addr <= hi and not mn.startswith("nop") and mn != "xchg":
                    n += 1
                    kind = classify(mn, ops)
                    if kind:
                        kinds[kind] += 1
        grand += n
        total.update(kinds)
        name = path.rsplit("/", 1)[-1].removesuffix(".c")
        print(f"{name:20s} {n:5d}  " + "  ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    print(f"{'TOTAL':20s} {grand:5d}  " + "  ".join(f"{k}={v}" for k, v in sorted(total.items())))


if __name__ == "__main__":
    main()
