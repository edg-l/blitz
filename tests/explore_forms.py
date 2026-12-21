#!/usr/bin/env python3
"""What would a better choice of instruction form be worth?

    python3 tests/explore_forms.py [--fn main] [--orders 24] kernel...

For each `live` kernel, compiles it once per alternative the e-graph holds (one
class forced to one other node, `BLITZ_FORCE`), keeps the variants whose `.text`
differs, and times them. Swapping two independent instructions can move a tight
loop by more than a form does, so a form is never judged on one order: the best
few and the default are each compiled under `--orders` list-scheduler
perturbations (`BLITZ_ORDER`), and forms are compared by the best and the median
over those. A form that wins is kept and the search repeats from it.

Prints, per kernel, cycles for:
  default    what the compiler emits
  order      the default's forms under the best order found
  forms      the best forms under the compiler's own order
  both       the best forms under the best order found
and the forms chosen, on runs made after the search ended, since the search's own
numbers are each the best of many. The second set of columns averages over the
code moved 0, 16, 32 and 48 bytes: a gain only the first set shows is where the
code landed. `--force "c12=node;c40=node"` times those forms without searching.
Timed by `cycles.py`; `disturbed` counts timings it could not get a clean run for.
"""
import argparse
import hashlib
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from cycles import measure, output

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINYC = os.environ.get("TINYC", f"{ROOT}/target/checked/tinyc")
# Bytes the code is moved by: a gain at only one of these is where the code landed.
SHIFTS = (0, 16, 32, 48)
ARGS = [str(i) for i in range(1, 101)]


class Kernel:
    def __init__(self, name, fn, work):
        self.src = f"{ROOT}/tests/lit/live/{name}.c"
        self.fn, self.work = fn, work
        self.by_text = {}   # .text hash -> cycles
        self.want = None
        self.disturbed = 0

    def env(self, forced, order, **more):
        env = dict(os.environ, BLITZ_DEBUG_FN=self.fn, **more)
        if forced:
            env["BLITZ_FORCE"] = ";".join(f"c{c}={n}" for c, n in sorted(forced.items()))
        if order is not None:
            env["BLITZ_ORDER"] = str(order)
        return env

    def compile(self, forced, order=None):
        """(path, hash of .text), or None if it does not compile."""
        key = hashlib.sha1(repr((sorted(forced.items()), order)).encode()).hexdigest()[:16]
        exe = f"{self.work}/{key}"
        r = subprocess.run([TINYC, "-O1", self.src, "-o", exe], capture_output=True,
                           env=self.env(forced, order))
        if r.returncode:
            return None
        text = subprocess.run(["objcopy", "-O", "binary", "-j", ".text", exe, "/dev/stdout"],
                              capture_output=True).stdout
        return exe, hashlib.sha1(text).hexdigest()

    def shifted(self, forced, order, shift):
        """`compile`, with the code moved `shift` bytes off its 64-byte boundary."""
        exe = f"{self.work}/{len(os.listdir(self.work))}"
        subprocess.run([TINYC, "-O1", "-c", self.src, "-o", exe + ".o"], check=True,
                       capture_output=True, env=self.env(forced, order))
        subprocess.run(["objcopy", "--set-section-alignment", ".text=16", exe + ".o"], check=True)
        with open(exe + ".s", "w") as f:
            f.write('.text\n.balign 64\n' + '.byte 0x90\n' * shift +
                    '.section .note.GNU-stack,"",@progbits\n')
        subprocess.run(["cc", "-no-pie", exe + ".s", exe + ".o", "-o", exe], check=True)
        return exe, f"{exe} at {shift}"

    def alternatives(self, forced):
        """(class, node text) for every legal node extraction passed over."""
        r = subprocess.run([TINYC, "-O1", self.src, "-o", f"{self.work}/dump"], text=True,
                           capture_output=True, env=self.env(forced, None, BLITZ_DEBUG="egraph"))
        out, cls, after = [], None, False
        for line in r.stderr.splitlines():
            if " after-rewrite:" in line:
                after = True
            elif " before-rewrite:" in line:
                after = False
            elif after and (m := re.match(r"\[egraph\] c(\d+) .*winner=(.*)", line)):
                cls = int(m[1]) if m[2] != "-" else None
            elif after and cls is not None and (
                    m := re.match(r"\[egraph\]   (.*?) +cost (\S+)( +<- extracted)?$", line)):
                if m[2] != "inf" and not m[3]:
                    out.append((cls, m[1]))
        return out

    def time(self, built, runs):
        """Cycles of each of `built`, timed against each other in interleaved rounds."""
        for exe, text in built:
            if text not in self.by_text:
                got = output(exe, ARGS)
                self.want = self.want or got
                if got != self.want:
                    sys.exit(f"WRONG CODE: {self.src} {exe}")
        for (_, text), (cycles, _, disturbed) in zip(
                built, measure([exe for exe, _ in built], ARGS, runs)):
            self.disturbed += disturbed
            self.by_text[text] = min(cycles, self.by_text.get(text, 1 << 62))
        return [self.by_text[text] for _, text in built]


def build_all(pool, k, variants):
    """{variant index: built}, one per distinct .text."""
    seen, out = set(), {}
    for i, built in enumerate(pool.map(lambda v: k.compile(*v), variants)):
        if built and built[1] not in seen:
            seen.add(built[1])
            out[i] = built
    return out


def over_orders(pool, k, forced, orders):
    """(best cycles, median cycles, best order) over the compiler's order and `orders` others."""
    variants = [(forced, None)] + [(forced, s) for s in range(orders)]
    built = build_all(pool, k, variants)
    times = dict(zip(built, k.time(list(built.values()), 2)))
    top = sorted(times, key=times.get)[:4]
    times |= zip(top, k.time([built[i] for i in top], 4))
    best = min(times, key=times.get)
    return times[best], statistics.median(times.values()), variants[best][1]


def search(pool, k, orders):
    """(forms worth forcing, order for them, variants tried), one form at a time."""
    best, median, order = over_orders(pool, k, {}, orders)
    forced, tried = {}, 0
    for _ in range(4):
        alts = [(c, n) for c, n in k.alternatives(forced) if c not in forced]
        variants = [(forced | {c: n}, None) for c, n in alts]
        here = k.compile(forced)
        built = {i: b for i, b in build_all(pool, k, variants).items() if b[1] != here[1]}
        tried += len(built)
        times = dict(zip(built, k.time(list(built.values()), 2)))
        step = None
        for i in sorted(times, key=times.get)[:6]:
            b, m, o = over_orders(pool, k, variants[i][0], orders)
            # Better at its best order and on a typical one: a single lucky
            # order is not a better form.
            if b < best * 0.99 and m < median * 0.995 and (step is None or b < step[0]):
                step = (b, m, variants[i][0], o)
        if step is None:
            break
        best, median, forced, order = step
    return forced, order, tried


def explore(pool, name, fn, orders, forced):
    """(per shift, cycles of [default, order, forms, both]), and what was chosen."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as work:
        k = Kernel(name, fn, work)
        k.time([k.compile({})], 5)
        base_order = over_orders(pool, k, {}, orders)[2]
        if forced is None:
            forced, order, tried = search(pool, k, orders)
        else:
            order, tried = over_orders(pool, k, forced, orders)[2], 0
        # Timed again from nothing, so the number that won the search is not the
        # number reported, and all of them together, so a slow spell is in each.
        answers = [({}, None), ({}, base_order), (forced, None), (forced, order)]
        built = [k.shifted(*a, shift) for shift in SHIFTS for a in answers]
        k.disturbed = 0
        times = k.time(built, 8)
        return [times[i:i + 4] for i in range(0, len(times), 4)], tried, k.disturbed, forced


def percents(rows):
    """Change against the default for order, forms and both, geomean over `rows`."""
    return [(math.exp(statistics.fmean(math.log(r[i] / r[0]) for r in rows)) - 1) * 100
            for i in (1, 2, 3)]


def show(rows):
    return "".join(f"{p:>+7.1f}%" for p in percents(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fn", default="main")
    ap.add_argument("--orders", type=int, default=24)
    ap.add_argument("--force", help="these forms (`BLITZ_FORCE` syntax) instead of a search")
    ap.add_argument("kernels", nargs="+")
    a = ap.parse_args()
    forced = None
    if a.force is not None:
        forced = {int(c[1:]): n for c, n in (f.split("=", 1) for f in a.force.split(";") if f)}
    print(f"{'':<29}{'as placed':^24}  {'over 4 placements':^24}")
    print(f"{'kernel':<18}{'default':>11}" + f"{'order':>8}{'forms':>8}{'both':>8}  " * 2 + "variants")
    placed, moved = [], []
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for name in a.kernels:
            rows, tried, disturbed, chosen = explore(pool, name, a.fn, a.orders, forced)
            placed.append(rows[0])
            moved += rows
            print(f"{name:<18}{rows[0][0]:>11}{show(rows[:1])}  {show(rows)}  {tried}"
                  + (f"  ({disturbed} disturbed)" if disturbed else ""), flush=True)
            for c, n in sorted(chosen.items()):
                print(f"    c{c}={n}", flush=True)
    print(f"{'geomean':<29}{show(placed)}  {show(moved)}")


if __name__ == "__main__":
    main()
