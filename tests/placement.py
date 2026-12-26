#!/usr/bin/env python3
"""Is a program slower, or only laid out unluckily?

    python3 tests/placement.py file.c ref-tinyc [new-tinyc] [--step 3] [-- args...]

Compiles the program with both compilers and times each at every `--step`th address of a
64-byte line, by putting that many bytes in front of its code. Prints the lowest, median and
highest cycles, and the branch mispredictions there.

One address says little where a branch depends on data: which jumps the predictor can tell
apart follows from the low bits of their addresses, and the same bytes then run 30% apart.
Where the ranges overlap and the medians agree, a difference in `compare_perf.sh` is this.
"""
import argparse
import os
import statistics
import subprocess
import sys
import tempfile

from cycles import counters, limited, quietest_core

LINE = 64


def build(tinyc, source, shift, folder):
    """The program with its code `shift` bytes into a line."""
    name = os.path.join(folder, f"{os.path.basename(tinyc)}-{shift}")
    run = lambda *command: subprocess.run(command, check=True, stderr=subprocess.DEVNULL)
    run(tinyc, source, "-O1", "-c", "-o", name + ".o")
    # The linker would otherwise round the address up again.
    run("objcopy", "--set-section-alignment", ".text=1", name + ".o")
    with open(name + ".s", "w") as pad:
        pad.write(f".text\n.p2align 6\n.skip {shift + LINE},0x90\n")
        pad.write('.section .note.GNU-stack,"",@progbits\n')
    run("gcc", name + ".s", name + ".o", "-o", name, "-lm")
    return name


def count(exe, args, core):
    """The fewest cycles of three runs, and the mispredictions of that one."""
    best = None
    for _ in range(3):
        stat = ["perf", "stat", "-x,", "-e", "cycles:u,branch-misses:u"]
        command = ["taskset", "-c", str(core), "setarch", "-R", *stat, *limited(exe, args)]
        run = subprocess.run(command, capture_output=True, text=True)
        events = counters(run.stderr)
        found = (events["", "cycles:u"], events["", "branch-misses:u"])
        best = min(best, found) if best else found
    return best


def main():
    argv, args = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, args = argv[:at], argv[at + 1:]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default = os.path.join(root, "target", os.environ.get("PROFILE", "checked"), "tinyc")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("ref")
    parser.add_argument("new", nargs="?", default=default)
    parser.add_argument("--step", type=int, default=3)
    options = parser.parse_args(argv)
    shifts = range(0, LINE, options.step)
    core = quietest_core()[0]
    with tempfile.TemporaryDirectory() as folder:
        sides = {}
        for side in ("ref", "new"):
            os.mkdir(os.path.join(folder, side))
            tinyc = os.path.abspath(getattr(options, side))
            sides[side] = [build(tinyc, options.source, shift, os.path.join(folder, side))
                           for shift in shifts]
        found = {side: [] for side in sides}
        for pair in zip(*sides.values()):
            for side, exe in zip(sides, pair):
                found[side].append(count(exe, args, core))
    print(f"{len(shifts)} addresses, Mcycles (thousand mispredictions)")
    for side, runs in found.items():
        runs.sort()
        cells = [runs[0], runs[len(runs) // 2], runs[-1]]
        shown = "  ".join(f"{name} {c / 1e6:8.1f} ({m / 1e3:.0f})"
                          for name, (c, m) in zip(("lowest", "median", "highest"), cells))
        print(f"{side}  {shown}  mean {statistics.mean(c for c, _ in runs) / 1e6:.1f}")


if __name__ == "__main__":
    main()
