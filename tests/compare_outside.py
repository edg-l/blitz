#!/usr/bin/env python3
"""Cycles of several builds of the programs that are not ours, against gcc's.

    cpu-turn --alone python3 tests/compare_outside.py [--runs 3] [--only "a b"] DIR...

Each DIR is a `BUILT` of `run_outside_perf.sh build`, oldest first. gcc's programs are those of
the last one. Every build of a program runs the same number of rounds, that of the last DIR:
`build` picks it anew each time, so two `rounds` files need not agree. The runs are those of
`cycles.py`, which looks for a quiet core, takes turns between the builds and repeats what a
neighbour disturbed. A program marked `disturbed` says nothing.
"""
import argparse
import math
import os

from cycles import measure

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--only", default="")
ap.add_argument("builds", nargs="+")
args = ap.parse_args()
last = args.builds[-1]
names = args.only.split() or sorted(p for p in os.listdir(last) if os.path.exists(f"{last}/{p}/rounds"))
labels = [os.path.basename(os.path.normpath(b))[:10] for b in args.builds]
print(f"{'of gcc':12}" + "".join(f"{label:>11}" for label in labels) + "   the last against the one before")
totals, counted = [0.0] * len(args.builds), 0
for name in names:
    with open(f"{last}/{name}/rounds") as f:
        rounds = f.read().strip()
    exes = [f"{b}/{name}/blitz" for b in args.builds] + [f"{last}/{name}/gcc"]
    *ours, gcc = measure(exes, ["1", "2", rounds], args.runs)
    ratios = [cycles / gcc[0] for cycles, *_ in ours]
    disturbed = any(r[-1] for r in [*ours, gcc])
    step = f"{100 * (ratios[-1] / ratios[-2] - 1):+7.1f}%" if len(ratios) > 1 else ""
    print(f"{name:12}" + "".join(f"     x{r:5.3f}" for r in ratios) + f"   {step}" + ("  disturbed" if disturbed else ""), flush=True)
    if not disturbed:
        counted += 1
        totals = [t + math.log(r) for t, r in zip(totals, ratios)]
if counted:
    print(f"{f'geomean {counted}':12}" + "".join(f"     x{math.exp(t / counted):5.3f}" for t in totals))
