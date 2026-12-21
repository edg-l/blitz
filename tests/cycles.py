#!/usr/bin/env python3
"""Cycles of one or more executables, on a machine that is doing other things.

    python3 tests/cycles.py [--runs 5] exe [exe...] -- [args...]

Prints `cycles instructions disturbed` per executable, in the order given: the
minimum user-mode cycles over the runs, and `disturbed` 1 when too few runs were
clean to trust it. The other harnesses import `measure`.

What a busy machine does to a cycle count, and what is done about each:

  - A program on the core's other hardware thread takes execution units and
    cache. The kernel's counters for that thread are read over exactly the run,
    and a run where it was active is repeated.
  - Another program on the same thread evicts the caches. Seen the same way, as
    cycles the thread spent beyond the executable's own.
  - Load drifts. Executables are interleaved, one run each per round, so a slow
    spell lands on all of them.
  - Addresses are randomized. That is turned off, and every executable runs from
    a path of one length with one environment, so stacks start alike.

What is left is the shared cache, memory bandwidth and clock. The minimum is
reported because all of them only add cycles.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile

# A run is clean when everything else on the core stayed under this share of the
# executable's own cycles. The kernel's timer and the exec itself are inside it.
FOREIGN = 0.08
# Rounds spent looking for clean runs, as a multiple of the runs asked for.
PATIENCE = 4
# Seconds of CPU time an executable may use. A limit the kernel holds the process
# to, so one that loops forever is stopped even if this script is gone, and a
# busy machine does not use it up.
CPU_LIMIT = int(os.environ.get("CPU_LIMIT", 20))


class Hung(Exception):
    """An executable that used up `CPU_LIMIT`."""


def limited(exe, args=()):
    """The command that runs `exe` under the limit."""
    return ["prlimit", f"--cpu={CPU_LIMIT}", exe, *args]


def output(exe, args=()):
    """What `exe` prints, or `Hung`."""
    r = subprocess.run(limited(exe, args), capture_output=True)
    if -r.returncode in (signal.SIGXCPU, signal.SIGKILL):
        raise Hung(exe)
    return r.stdout


def siblings(cpu):
    with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
        text = f.read().strip()
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def counters(stderr):
    """{(cpu or "", event): count} from `perf stat -x,`, with or without `-A`."""
    out = {}
    for line in stderr.splitlines():
        f = line.split(",")
        cpu, f = (f[0], f[1:]) if f[0].startswith("CPU") else ("", f)
        if len(f) > 2 and f[0].isdigit():
            out[cpu, f[2]] = int(f[0])
    return out


def quietest_core():
    """The hardware threads of the physical core that did least just now."""
    r = subprocess.run(["perf", "stat", "-x,", "-a", "-A", "-e", "cycles", "sleep", "0.2"],
                       capture_output=True, text=True)
    busy = {int(cpu[3:]): n for (cpu, _), n in counters(r.stderr).items()}
    cores = {tuple(siblings(c)) for c in os.sched_getaffinity(0)}
    return min(sorted(cores), key=lambda core: sum(busy.get(c, 0) for c in core))


def run_once(exe, args, core):
    """(cycles, instructions, share of foreign cycles) of one run."""
    own = ["perf", "stat", "-x,", "-o", exe + ".own", "-e", "cycles:u,instructions:u,cycles:k",
           "taskset", "-c", str(core[0]), "setarch", "-R", *limited(exe, args)]
    # `perf` itself stays off the core, or its own start and exit count as foreign.
    others = ",".join(str(c) for c in sorted(os.sched_getaffinity(0) - set(core)))
    r = subprocess.run(["taskset", "-c", others, "perf", "stat", "-x,", "-A", "-C",
                        ",".join(map(str, core)), "-e", "cycles", *own], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True,
                       env={"PATH": os.environ["PATH"], "LC_ALL": "C"})
    with open(exe + ".own") as f:
        mine = counters(f.read())
    total = sum(n for (_, e), n in counters(r.stderr).items() if e == "cycles")
    user = mine["", "cycles:u"]
    return user, mine["", "instructions:u"], (total - user - mine["", "cycles:k"]) / user


def measure(exes, args, runs=5):
    """[(cycles, instructions, disturbed)] per executable, or `Hung` if one never ends."""
    for exe in exes:
        output(exe, args)
    clean = [[] for _ in exes]
    dirty = [[] for _ in exes]
    with tempfile.TemporaryDirectory() as work:
        local = []
        for i, exe in enumerate(exes):
            local.append(f"{work}/{i:06}")
            shutil.copy(exe, local[-1])
        for round_ in range(runs * PATIENCE):
            # Chosen again as the rounds go: the load moves between cores.
            if round_ % runs == 0:
                core = quietest_core()
            for i, exe in enumerate(local):
                if len(clean[i]) < runs:
                    cycles, insts, foreign = run_once(exe, args, core)
                    (clean if foreign < FOREIGN else dirty)[i].append((cycles, insts))
            if all(len(c) >= runs for c in clean):
                break
    return [(*min(c or d), int(len(c) * 2 < runs)) for c, d in zip(clean, dirty)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("exes", nargs="+")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    try:
        for result in measure(a.exes, argv[cut + 1:], a.runs):
            print(*result)
    except Hung as e:
        sys.exit(f"HUNG: {e} used {CPU_LIMIT}s of CPU time")


if __name__ == "__main__":
    main()
