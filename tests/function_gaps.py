#!/usr/bin/env python3
"""Which functions of the programs that are not ours lose the most cycles to gcc's.

    cpu-turn --alone python3 tests/function_gaps.py [--only "a b"] [--top 30] DIR
    cpu-turn --alone python3 tests/function_gaps.py --swap PROGRAM:FUNCTION[:FILE] [--runs 5] DIR

DIR is a `BUILT` of `run_outside_perf.sh build`.

The list comes from samples of `cycles:u`. A function that one compiler inlined has its cycles in its
callers, so a loss beside `gcc inlines it` may be a gain in one of those. The samples do not watch
for neighbours as `cycles.py` does: they rank, and `--swap` measures.

`--swap` says what a function can give before anyone looks for the cause. gcc's assembly of the
whole file is linked behind our objects with its symbols renamed. What it refers to is ours wherever our
object has it, so there is one copy of the program's data. Then the first bytes of our function
become a jump to gcc's. The program it is compared with is the same file without the jump, so nothing
else has moved. Calls we inlined still run our code.
"""
import argparse
import collections
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile

from cycles import measure, output, quietest_core

SAMPLES = 4000
# The fewest cycles between two samples. The kernel drops what comes faster than
# `kernel.perf_event_max_sample_rate`, which is about 10000 per second. Odd, so as not to fall in step with
# a loop.
PERIOD = 600_001
# Zen 4's names, no more in a group than there are counters.
COUNTED = [
    {"instructions": "instructions:u", "operations": "ex_ret_ops:u", "loads": "ls_dispatch.ld_dispatch:u",
     "stores": "ls_dispatch.store_dispatch:u", "taken jumps": "ex_ret_brn_tkn:u"},
    {"mispredicted": "ex_ret_brn_misp:u", "blocked loads": "ls_bad_status2.stli_other:u",
     "forwarded loads": "ls_stlf:u", "L1 misses": "ls_any_fills_from_sys.all:u"},
]
# Of gcc's optimizations across functions, those that let a function rely on how gcc compiled another
# one, or that change its parameters.
ALONE = ["-fno-ipa-ra", "-fno-ipa-sra", "-fno-ipa-cp", "-fno-ipa-icf", "-fno-ipa-stack-alignment", "-fno-partial-inlining"]
NAME = re.compile(r"(?<![\w.%])[A-Za-z_][\w.$]*")
CLONE = re.compile(r"\.(part|constprop|isra|cold|lto_priv)\b.*")


def run(*command):
    r = subprocess.run(command, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{' '.join(command[:3])}: {r.stderr.strip()[:600]}")
    return r.stdout


def rounds_of(folder):
    with open(f"{folder}/rounds") as f:
        return f.read().strip()


def functions(exe):
    """{name: size}, with gcc's clones of a function counted under it."""
    sizes = collections.Counter()
    for line in run("nm", "-S", "--defined-only", exe).splitlines():
        f = line.split()
        if len(f) == 4 and f[2] in "tTwW":
            sizes[CLONE.sub("", f[3])] += int(f[1], 16)
    return sizes


def cycles_of(exe, args):
    counted = subprocess.run(["perf", "stat", "-x,", "-e", "cycles:u", exe, *args], stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True).stderr
    return next(int(line.split(",")[0]) for line in counted.splitlines() if "cycles:u" in line)


def samples(exe, rounds, period, core):
    """{function: cycles}"""
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(["perf", "record", "-q", "-e", "cycles:u", "-c", str(period), "-o", f"{work}/data",
                        "taskset", "-c", str(core[0]), exe, "1", "2", str(rounds)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        names = run("perf", "script", "-i", f"{work}/data", "-F", "ip,sym").splitlines()
    found = collections.Counter(CLONE.sub("", n.split()[1]) for n in names if len(n.split()) > 1)
    if sum(found.values()) < SAMPLES / 2:
        sys.exit(f"{exe}: {sum(found.values())} samples, {SAMPLES} expected")
    return {name: n * period for name, n in found.items()}


def rank(build, names, top):
    core = quietest_core()
    rows = []
    for program in names:
        folder = f"{build}/{program}"
        rounds = int(rounds_of(folder))
        # One run of more rounds in place of several: starting `perf` takes longer than a short program.
        cycles = cycles_of(f"{folder}/gcc", ["1", "2", str(rounds)])
        times = -(-SAMPLES * PERIOD // cycles)
        period = max(PERIOD, cycles // SAMPLES | 1)
        ours, gccs = (samples(f"{folder}/{who}", rounds * times, period, core) for who in ("blitz", "gcc"))
        gcc_cycles = sum(gccs.values())
        size, gcc_size = (functions(f"{folder}/{who}") for who in ("blitz", "gcc"))
        for name in set(ours) | set(gccs):
            a, b = ours.get(name, 0), gccs.get(name, 0)
            note = "" if name in gcc_size else "gcc inlines it" if name in size else "library"
            note = note if name in size or name not in gcc_size else "we inline it"
            rows.append(((a - b) / gcc_cycles, program, name, a / times / 1e6, b / times / 1e6, size[name], gcc_size[name], note))
        print(f"{program:11} x{sum(ours.values()) / gcc_cycles:.2f}", file=sys.stderr, flush=True)
    rows.sort(reverse=True)
    print(f"{'lost':>6}  {'program':11}{'function':36}{'Mcycles':>9}{'gcc':>8}{'bytes':>8}{'gcc':>7}")
    for lost, program, name, a, b, size, gcc_size, note in rows[:top]:
        print(f"{100 * lost:5.1f}%  {program:11}{name[:35]:36}{a:9.1f}{b:8.1f}{size:8}{gcc_size:7}  {note}")


def symbols(obj):
    """{name: whether it is global} of what `obj` defines."""
    lines = [line.split() for line in run("nm", "--defined-only", obj).splitlines()]
    return {f[2]: f[1].isupper() for f in lines if len(f) == 3}


def owners(lines, called):
    """For each line of assembly the function it is in, or None."""
    out, inside = [], None
    for line in lines:
        label = re.match(r"([A-Za-z_][\w.$]*):", line)
        if label and label[1] in called:
            inside = label[1]
        out.append(inside)
        if inside and re.match(rf"\s*\.size\s+{re.escape(inside)},", line):
            inside = None
    return out


def operands(line):
    """The part of a line of assembly that refers to symbols, as an index. The mnemonic may be some function's name."""
    word = line.split(None, 1)[0] if line.strip() else ""
    names = not word or word.startswith((".string", ".ascii", ".section", ".file", ".ident"))
    return len(line) if names else line.index(word) + len(word)


def renamed(asm, ours, function):
    """gcc's assembly with what it defines called `name__gcc`, and the names in `ours` it refers to.

    `function` and what only gcc has of the functions it calls refer to ours. The rest of the file is not
    reached and refers to itself.
    """
    lines = asm.split("\n")
    called = set(re.findall(r"^\s*\.type\s+([\w.$]+),\s*@function", asm, re.M))
    defined = set(re.findall(r"^([A-Za-z_][\w.$]*):", asm, re.M)) | set(re.findall(r"^\s*\.comm\s+([\w.$]+)", asm, re.M))
    # A static variable of a function is `name.7` in gcc's, with another number or none in ours.
    plain = lambda name: re.sub(r"\.\d+$", "", name)
    by_plain, theirs = collections.defaultdict(list), collections.Counter(map(plain, defined))
    for name in ours:
        by_plain[plain(name)].append(name)

    def counterpart(name):
        """What `name` is called in our object, or None if only gcc has it."""
        same = [name] if name in ours else by_plain[plain(name)]
        if name == function or not same:
            return None
        if name not in ours and (len(same) > 1 or theirs[plain(name)] > 1):
            sys.exit(f"cannot tell which of ours {name} is")
        return same[0]

    owner = owners(lines, called)
    refers = collections.defaultdict(set)
    for line, inside in zip(lines, owner):
        if inside:
            refers[inside] |= defined.intersection(NAME.findall(line, operands(line)))
    reached, todo, used = set(), [function], {}
    while todo:
        at = todo.pop()
        reached.add(at)
        for name in refers[at]:
            same = counterpart(name)
            if same:
                used[name] = same if ours[same] else same + "__ours"
            elif name in called and name not in reached:
                todo.append(name)
    out = []
    for line, inside in zip(lines, owner):
        word = line.split(None, 1)[0] if line.strip() else ""
        if word in (".globl", ".weak", ".hidden"):
            continue
        shared = used if inside in reached and word != ".size" else {}
        own = lambda m: shared.get(m[0], m[0] + "__gcc") if m[0] in defined else m[0]
        start = 0 if word.endswith(":") else operands(line)
        out.append(line[:start] + NAME.sub(own, line[start:]))
    return "\n".join(out), {counterpart(name) for name in used}


def jump_to(exe, start, to):
    """Makes the code of `exe` at the symbol `start` a jump to the symbol `to`."""
    at = {}
    for line in run("nm", "-S", "--defined-only", exe).splitlines():
        f = line.split()
        at[f[-1]] = (int(f[0], 16), int(f[1], 16) if len(f) == 4 else 0)
    (here, size), (there, _) = at[start], at[to]
    if size < 5:
        sys.exit(f"{start} has no room for a jump")
    text = next(line.split() for line in run("objdump", "-h", exe).splitlines() if " .text " in line)
    offset = here - int(text[3], 16) + int(text[5], 16)
    with open(exe, "r+b") as f:
        f.seek(offset)
        f.write(b"\xe9" + struct.pack("<i", there - here - 5))


def swapped(folder, function, work, unit=""):
    """Our program with gcc's `function` linked in and not used, and the one that uses it."""
    objects = sorted(glob.glob(f"{folder}/*.o"))
    holders = [o for o in objects if unit in os.path.basename(o) and function in symbols(o)]
    if len(holders) != 1:
        found = " ".join(os.path.basename(o) for o in holders)
        sys.exit(f"{function} is in {len(holders)} of our objects, name one with PROGRAM:FUNCTION:FILE: {found}")
    ours = symbols(holders[0])
    source = f"{work}/unit.c"
    with open(holders[0][:-2] + ".c") as f, open(source, "w") as out:
        # Keeps gcc from leaving out a function that it inlines everywhere.
        out.write(f.read() + f"\nvoid *kept__gcc = (void *){function};\n")
    run("gcc", "-O2", "-w", "-S", "-fno-pie", *ALONE, source, "-o", f"{work}/unit.s")
    with open(f"{work}/unit.s") as f:
        asm, used = renamed(f.read(), ours, function)
    with open(f"{work}/gcc.s", "w") as f:
        f.write(asm)
    local = [name for name in used | {function} if not ours[name]]
    flags = [flag for name in local for flag in (f"--globalize-symbol={name}", f"--redefine-sym={name}={name}__ours")]
    run("objcopy", *flags, holders[0], f"{work}/ours.o")
    # objcopy makes a symbol global by the name it had or by its new one, depending on the version.
    run("objcopy", *(f"--globalize-symbol={name}__ours" for name in local), f"{work}/ours.o")
    others = [f"{work}/ours.o" if o == holders[0] else o for o in objects]
    base, swap = f"{work}/base", f"{work}/swap"
    run("gcc", "-no-pie", *others, f"{work}/gcc.s", "-o", base, "-lm")
    run("cp", base, swap)
    jump_to(swap, function + ("" if ours[function] else "__ours"), function + "__gcc")
    return base, swap


def counts(exe, args):
    """What says why one program is slower than another and does not need a quiet machine."""
    found = {}
    for events in COUNTED:
        text = subprocess.run(["perf", "stat", "-x,", "-e", ",".join(events.values()), exe, *args],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True).stderr
        lines = [line.split(",") for line in text.splitlines() if line.count(",") > 3]
        found |= {name: int(line[0]) if line[0].isdigit() else 0 for name, line in zip(events, lines)}
    return found


def price(build, runs, program, function, unit=""):
    folder = f"{build}/{program}"
    args = ["1", "2", rounds_of(folder)]
    with tempfile.TemporaryDirectory(dir=os.path.expanduser("~/.cache")) as work:
        base, swap = swapped(folder, function, work, unit)
        if output(base, args) != output(swap, args):
            sys.exit(f"{program} prints something else with gcc's {function}")
        before, after = counts(base, args), counts(swap, args)
        ours, theirs, gcc = measure([base, swap, f"{folder}/gcc"], args, runs)
    gain, gap = ours[0] - theirs[0], ours[0] - gcc[0]
    note = "  disturbed" if any(r[-1] for r in (ours, theirs, gcc)) else ""
    print(f"{program}:{function}: ours {ours[0] / 1e6:.1f}, with gcc's {theirs[0] / 1e6:.1f} ({-100 * gain / ours[0]:+.1f}%), "
          f"gcc {gcc[0] / 1e6:.1f} Mcycles; {100 * gain / gap:.0f}% of the gap{note}")
    print("    with gcc's, in millions: " + ", ".join(f"{name} {before[name] / 1e6:.1f} to {after[name] / 1e6:.1f}" for name in before), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--swap", action="append", default=[])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("build")
    args = ap.parse_args()
    for pair in args.swap:
        price(args.build, args.runs, *pair.split(":"))
    if not args.swap:
        names = args.only.split() or sorted(p for p in os.listdir(args.build) if os.path.exists(f"{args.build}/{p}/rounds"))
        rank(args.build, names, args.top)


if __name__ == "__main__":
    main()
