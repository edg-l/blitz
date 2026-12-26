#!/usr/bin/env python3
"""From a failing program to what to look at first.

    python3 tests/fuzz/triage.py PROGRAM.c [--opt -O0|-O1]
    python3 tests/fuzz/triage.py SHAPE SEED        a program of tests/fuzz/run_fuzz.sh

Finds the level that fails, reduces the program with reduce.py, and then says, for the
reduced one:

  * which single passes, turned the other way with BLITZ_PASSES, make it right,
  * what BLITZ_VERIFY says, by its checks and by running the IR after every pass,
  * how the code differs between the failing build and the first one that is right.

A pass that makes it right is where to start and may not be the culprit: it can hide a
bug of a later pass by not making the shape that pass gets wrong.

BLITZ_STRESS and BLITZ_PASSES are kept, so a failure that needs them reproduces. The
reduced program and both listings stay in the directory it names. TINYC, CC and JOBS are
honoured.
"""
import argparse
import difflib
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from reduce import Oracle, reduce_lines, run

ROOT = Path(__file__).resolve().parents[2]
TINYC = os.path.abspath(os.environ.get("TINYC", ROOT / "target/checked/tinyc"))
JOBS = int(os.environ.get("JOBS", os.cpu_count()))
DIFF_LINES = 60


def generate(shape, seed, out):
    script = 'ROOT="$1"; . "$1/tests/lib.sh"; generate_program "$2" "$3" "$4"'
    subprocess.run(["sh", "-c", script, "_", ROOT, shape, seed, out], check=True)


def failing_oracle(text, levels, cc):
    """The first level that fails, as an oracle that holds the reducer to that failure."""
    for level in levels:
        for crash in (False, True):
            oracle = Oracle(cc, TINYC, level, want_compile_failure=crash)
            if oracle.fails(text):
                oracle.calibrate_ub_check(text)
                return oracle
    return None


def tinyc(src, level, *flags, **env):
    return subprocess.run(
        [TINYC, src, level, *flags],
        capture_output=True, text=True, timeout=120, env={**os.environ, **env},
    )


def pass_names(src):
    """The passes BLITZ_PASSES knows, from the error that lists them."""
    refused = tinyc(src, "-O1", "-c", "-o", os.devnull, BLITZ_PASSES="-?").stderr
    return re.search(r"known: (.*)", refused)[1].split(", ")


def with_pass(switch):
    given = os.environ.get("BLITZ_PASSES")
    return f"{given},{switch}" if given else switch


def is_right(src, level, switch, want, work):
    """Whether the program compiled with one pass switched gives the right answer."""
    out = work / f"prog{switch}"
    built = tinyc(src, level, "-o", str(out), BLITZ_PASSES=with_pass(switch))
    if built.returncode != 0:
        return False
    ran = run([str(out)])
    return ran is not None and (ran.returncode, ran.stdout) == want


def curing_switches(src, level, want, work):
    switches = [sign + name for name in pass_names(src) for sign in "-+"]
    with ThreadPoolExecutor(JOBS) as pool:
        right = pool.map(lambda s: is_right(src, level, s, want, work), switches)
        return [s for s, ok in zip(switches, right) if ok]


def first_complaint(src, level, mode):
    checked = tinyc(src, level, "-c", "-o", os.devnull, BLITZ_VERIFY=mode)
    if checked.returncode == 0:
        return "nothing"
    return "\n    ".join(checked.stderr.strip().splitlines()[:6])


def listing(src, level, path, **env):
    text = tinyc(src, level, "--emit-asm", **env).stdout
    path.write_text(text)
    # Addresses and encodings differ from the first changed instruction on.
    return [re.sub(r"^\s*[0-9a-f]+:\s*((?:[0-9a-f]{2} )+\s*)?", "  ", l) for l in text.splitlines()]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("program", help="a C file, or a fuzz shape")
    ap.add_argument("seed", nargs="?")
    ap.add_argument("--opt", choices=["-O0", "-O1"], help="look at this level only")
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="blitz_triage_"))
    whole, reduced = work / "whole.c", work / "reduced.c"
    if args.seed:
        generate(args.program, args.seed, whole)
    else:
        whole.write_text(Path(args.program).read_text())

    cc = os.environ.get("CC", "cc")
    levels = [args.opt] if args.opt else ["-O0", "-O1"]
    oracle = failing_oracle(whole.read_text(), levels, cc)
    if oracle is None:
        print(f"no failure at {' or '.join(levels)}: {whole}")
        return 1
    level = oracle.opt
    kind = "does not compile" if oracle.want_compile_failure else "gives a wrong answer"
    print(f"{level} {kind}")

    save = lambda lines: reduced.write_text("".join(lines))
    lines = whole.read_text().splitlines(keepends=True)
    small = reduce_lines(lines, oracle, JOBS, save)
    save(small)
    print(f"\nreduced from {len(lines)} to {len(small)} lines: {reduced}\n")
    print("".join(small))

    src = str(reduced)
    ref = work / "ref"
    subprocess.run([cc, "-w", "-O0", src, "-o", ref, "-lm"], check=True)
    answer = run([str(ref)])
    cures = curing_switches(src, level, (answer.returncode, answer.stdout), work)
    print(f"right with one pass switched: {' '.join(cures) or 'none'}")
    print(f"BLITZ_VERIFY=strict: {first_complaint(src, level, 'strict')}")
    print(f"BLITZ_VERIFY=run: {first_complaint(src, level, 'run')}")

    if cures and not oracle.want_compile_failure:
        bad = listing(src, level, work / "wrong.s")
        good = listing(src, level, work / "right.s", BLITZ_PASSES=with_pass(cures[0]))
        diff = list(difflib.unified_diff(bad, good, "wrong", f"right ({cures[0]})", lineterm=""))
        print(f"\nlistings: {work}/wrong.s {work}/right.s")
        print("\n".join(diff[:DIFF_LINES]))
        if len(diff) > DIFF_LINES:
            print(f"... {len(diff) - DIFF_LINES} more lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
