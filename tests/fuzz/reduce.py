#!/usr/bin/env python3
"""Line-based delta debugger for a C program that blitz miscompiles.

Repeatedly deletes lines, brace blocks and brace pairs, and keeps any deletion
that leaves the program still failing, until nothing more can go. A candidate counts as still failing when

  * the reference compiler accepts it,
  * `cc -O0` and `cc -O2` agree, one with every local starting as zeros and the other
    as a pattern, which is the cheap check that the reduction has not introduced
    undefined behaviour and started comparing against noise,
  * blitz still compiles it,
  * blitz still disagrees with the reference, and
  * the reference's address and undefined-behaviour sanitizers find nothing. The two levels
    can agree on what lies behind the end of a constant table.

The "blitz still compiles it" condition is what keeps the reduction on the bug
it started from. Without it the search happily drifts onto any internal panic or
"cannot allocate registers" it can reach, which is a different bug and usually an
easier one to reach -- the first run of this script turned a wrong-value bug into
a missing-return crash in nine steps. Pass --want-compile-failure to reduce a
crash on purpose.

Usage: reduce.py INPUT.c [-o OUT.c] [--opt -O0] [--cc cc]

Candidates are tested JOBS at a time (default: every core). Every deletion in a
batch that fails on its own is tried together with the others, and when the
combination does not fail the first of them is kept alone. With -o the best
program so far is written after every step, so an interrupted run keeps its
progress.

The generator's own `// OUTPUT:` prediction stops being valid the moment a line
is deleted, so the reference compiler is the oracle here.
"""
import argparse, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

# Deleting a loop's increment makes a program that never ends.
TIMEOUT = 10

def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None

class Oracle:
    def __init__(self, cc, blitz, opt, want_compile_failure=False):
        self.cc, self.blitz, self.opt = cc, blitz, opt
        self.want_compile_failure = want_compile_failure
        self.ub_check = self.sanitize = False
        # Deleted with the oracle.
        self.work = tempfile.TemporaryDirectory(prefix="reduce_")
        self.dir = self.work.name

    def _build_run(self, compiler_cmd, binary):
        built = run(compiler_cmd)
        if built is None or built.returncode != 0:
            return None
        p = run([binary])
        return p and (p.returncode, p.stdout)

    # Reductions that fall off the end of a non-void function, or read a local
    # the reducer just stopped initialising, are undefined -- and both are
    # exactly what deleting lines produces. `cc -O0` and `cc -O2` agreeing does
    # not catch them: an uninitialised read usually lands on the same garbage at
    # both levels, and a missing return usually leaves the same register alone.
    # Two reductions were chased as miscompiles before this check existed, and a
    # third the first time this script was pointed at a program with an array.
    #
    # These warnings are conservative in the right direction: a candidate the
    # compiler is unsure about is one the oracle cannot vouch for either.
    # The generator's own `extern int printf(char*, int)` conflicts with the
    # builtin, which is unrelated to anything a reduction can introduce.
    UB_WARNINGS = [
        "-Wno-builtin-declaration-mismatch",
        "-Werror=return-type",
        "-Werror=uninitialized",
        "-Werror=maybe-uninitialized",
    ]

    # What an uninitialised local holds, which makes the two references disagree about a
    # program that reads one. The warnings miss an array whose filling loop is gone.
    ZEROED = ["-ftrivial-auto-var-init=zero"]
    PATTERNED = ["-ftrivial-auto-var-init=pattern"]

    def _is_well_defined(self, src):
        # The build commands pass -w, which silences everything, so ask
        # separately and only about the constructs deleting a line introduces.
        #
        # This must be a real -O2 compile, not -fsyntax-only: reaching the end
        # of a non-void function and reading an uninitialised local are both
        # found by the optimiser's dataflow, and neither is reported without it.
        # With -fsyntax-only this check passed a reduction that had lost two
        # `return`s and seven of eight array initialisers.
        if not self.ub_check:
            return True
        cmd = [self.cc, "-O2", "-c", "-o", os.devnull] + self.UB_WARNINGS + [src]
        checked = run(cmd)
        return checked is not None and checked.returncode == 0

    def _is_clean(self, src, binary):
        """Whether the program runs to its end under the reference's sanitizers."""
        flags = ["-w", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
        built = run([self.cc, *flags, src, "-o", binary, "-lm"])
        if built is None or built.returncode != 0:
            return False
        ran = run([binary])
        return ran is not None and b"Sanitizer" not in ran.stderr and b"runtime error" not in ran.stderr

    def calibrate_ub_check(self, text):
        """Enable each UB check only if the starting program passes it.

        The flag set is not portable -- gcc and clang disagree about which
        -W names exist -- and a compiler that rejects an option rejects the
        whole invocation, which would read as "every candidate is undefined"
        and reduce nothing. Anchoring on the input means the check can only
        ever reject candidates the original did not have.
        """
        src = os.path.join(self.dir, "cal.c")
        with open(src, "w") as f:
            f.write(text)
        self.ub_check = True
        if not self._is_well_defined(src):
            self.ub_check = False
            print("note: UB warning check unavailable, reductions may introduce UB",
                  file=sys.stderr)
        self.sanitize = self._is_clean(src, os.path.join(self.dir, "cal"))
        if not self.sanitize:
            print("note: sanitizers unavailable, reductions may introduce UB", file=sys.stderr)

    def fails(self, text):
        with tempfile.TemporaryDirectory(dir=self.dir) as work:
            return self._fails_in(work, text)

    def _fails_in(self, work, text):
        src = os.path.join(work, "c.c")
        with open(src, "w") as f:
            f.write(text)
        if not self._is_well_defined(src):
            return False
        ref0 = os.path.join(work, "ref0")
        ref2 = os.path.join(work, "ref2")
        r0 = self._build_run([self.cc, "-w", "-O0", *self.ZEROED, src, "-o", ref0, "-lm"], ref0)
        if r0 is None:
            return False
        r2 = self._build_run([self.cc, "-w", "-O2", *self.PATTERNED, src, "-o", ref2, "-lm"], ref2)
        # Disagreement between the reference's own levels means the reduction
        # has introduced undefined behaviour; the program no longer has one
        # right answer to hold blitz to.
        if r2 is None or r0 != r2:
            return False
        out = os.path.join(work, "b")
        b = self._build_run([self.blitz, self.opt, src, "-o", out], out)
        if b is None:
            return self.want_compile_failure
        if self.want_compile_failure or b == r0:
            return False
        return not self.sanitize or self._is_clean(src, os.path.join(work, "clean"))

def line_runs(size):
    """Candidates deleting each run of `size` lines."""
    return lambda lines: [
        set(range(start, min(start + size, len(lines))))
        for start in range(0, len(lines), size)
    ]

def blocks(lines):
    """Candidates deleting a whole brace block, and its braces alone.

    Neither is a run of lines whose deletion parses on the way there: taking
    the `if (x) {` without its `}` never does. Outermost first, so a block that
    can go takes everything inside it along. A block closed by `} else {` is one
    candidate with the arms after it; its braces do not come off on their own.
    """
    whole, unwrapped, opened = [], [], []
    for i, line in enumerate(lines):
        text = line.strip()
        if text.startswith("}") and opened:
            if text.endswith("{"):
                opened[-1][1] = False
                continue
            start, plain = opened.pop()
            whole.append(set(range(start, i + 1)))
            if plain:
                unwrapped.append({start, i})
        elif text.endswith("{"):
            opened.append([i, True])
    return sorted(whole, key=len, reverse=True) + unwrapped

def sweep(lines, candidates, oracle, pool, jobs, save):
    """Try every candidate deletion once, `jobs` at a time."""
    todo = candidates(lines)
    gone = set()

    def fails_without(deleted):
        return oracle.fails("".join(l for i, l in enumerate(lines) if i not in deleted))

    while todo:
        # What an earlier deletion already took is no longer a candidate.
        todo = [c for c in todo if not c <= gone]
        batch, todo = todo[:jobs], todo[jobs:]
        verdicts = pool.map(lambda c: fails_without(gone | c), batch)
        good = [c for c, failed in zip(batch, verdicts) if failed]
        if not good:
            continue
        together = gone.union(*good)
        if len(good) > 1 and not fails_without(together):
            together = gone | good[0]
            todo = good[1:] + todo
        gone = together
        save([l for i, l in enumerate(lines) if i not in gone])
    return [l for i, l in enumerate(lines) if i not in gone]

def reduce_lines(lines, oracle, jobs, save):
    with ThreadPoolExecutor(jobs) as pool:
        while True:
            before = len(lines)
            lines = sweep(lines, blocks, oracle, pool, jobs, save)
            chunk = max(len(lines) // 2, 1)
            while chunk >= 1:
                lines = sweep(lines, line_runs(chunk), oracle, pool, jobs, save)
                chunk //= 2
            if len(lines) == before:
                return lines

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--out")
    ap.add_argument("--opt", default="-O0")
    ap.add_argument("--cc", default="cc")
    ap.add_argument(
        "--want-compile-failure",
        action="store_true",
        help="reduce a blitz crash or compile error instead of a wrong answer",
    )
    ap.add_argument(
        "--blitz",
        default=os.path.join(os.path.dirname(__file__), "../../target/checked/tinyc"),
    )
    ap.add_argument(
        "--jobs", type=int, default=int(os.environ.get("JOBS", os.cpu_count()))
    )
    args = ap.parse_args()

    text = open(args.input).read()
    oracle = Oracle(
        args.cc, os.path.abspath(args.blitz), args.opt, args.want_compile_failure
    )
    oracle.calibrate_ub_check(text)
    if not oracle.fails(text):
        print("input does not fail the oracle; nothing to reduce", file=sys.stderr)
        return 1

    lines = text.splitlines(keepends=True)
    print(f"start: {len(lines)} lines", file=sys.stderr)

    def save(lines):
        if args.out:
            with open(args.out, "w") as f:
                f.write("".join(lines))

    save(lines)
    lines = reduce_lines(lines, oracle, args.jobs, save)
    print(f"done:  {len(lines)} lines", file=sys.stderr)
    if not args.out:
        sys.stdout.write("".join(lines))
    return 0

if __name__ == "__main__":
    sys.exit(main())
