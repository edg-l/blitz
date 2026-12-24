#!/usr/bin/env python3
"""Do the checks catch the bugs they are there for?

    python3 tests/plant.py [patch...]      (default: every tests/plants/*.patch)

Each patch puts one bug into the compiler. Above its diff, a line `check: COMMAND` names
what has to fail because of it. The patch is applied to a copy of the working tree in
~/.cache/blitz-plant, so the tree itself is never broken, and the command runs here with
TINYC and BLITZTEST naming the planted build. It also runs once on the build without a
bug, where it has to pass.

A line `unit: NAME` instead runs the library's unit tests whose path holds NAME, in the
copy: a `cargo test` given as a `check` would test the working tree, which has no bug.

The verdict per patch is one of

    caught          the command failed
    MISSED          it passed: the check does not see this bug
    DID NOT BUILD   the planted source is not valid Rust
    DID NOT APPLY   the source moved on; make the patch again
    BROKEN CHECK    the command fails without the bug too

The planted compilers stay in ~/.cache/blitz-plant/bin/<patch>/ until the next run.

`git diff` of a hand-made bug is a patch: add the `check:` line on top. CARGO="cargo gc"
and JOBS are honoured. A run waits for one already going.
"""
import fcntl
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY = Path.home() / ".cache/blitz-plant"
TREE = COPY / "tree"
BINARIES = ("tinyc", "blitztest")
# Checks run at a time, sharing the cores.
LANES = 4
JOBS = int(os.environ.get("JOBS", os.cpu_count()))


def sync():
    """Makes the copy the working tree again. A file that differs is written, which gives
    it a new time: cargo would not rebuild for one put back with its old time."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    names = {name for name in listed.split("\0") if (ROOT / name).is_file()}
    # One that is gone from the working tree would still be compiled, or clash with what
    # took its place. What the builds made is under target/.
    for folder in filter(Path.is_dir, TREE.glob("*")):
        if folder.name != "target":
            for old in filter(Path.is_file, folder.rglob("*")):
                if str(old.relative_to(TREE)) not in names:
                    old.unlink()
    for name in sorted(names):
        source, target = ROOT / name, TREE / name
        content = source.read_bytes()
        if not target.is_file() or target.read_bytes() != content:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


def build(name):
    """Builds the copy and keeps its binaries. Returns their directory, or the error."""
    cargo = os.environ.get("CARGO", "cargo").split()
    packages = [arg for binary in BINARIES for arg in ("-p", binary)]
    built = subprocess.run(
        [*cargo, "build", "--profile", "checked", *packages],
        cwd=TREE, capture_output=True, text=True,
    )
    if built.returncode != 0:
        error = re.search(r"^error.*", built.stderr, re.M)
        return None, error[0] if error else built.stderr[-300:]
    out = COPY / "bin" / name
    out.mkdir(parents=True, exist_ok=True)
    for binary in BINARIES:
        shutil.copy2(TREE / "target/checked" / binary, out / binary)
    return out, None


def check_passes(command, binaries):
    """Runs a check on a build, adding its output to check.log beside it."""
    env = {
        **os.environ,
        "TINYC": str(binaries / "tinyc"),
        "BLITZTEST": str(binaries / "blitztest"),
        "JOBS": str(max(1, JOBS // LANES)),
    }
    with open(binaries / "check.log", "a") as out:
        ran = subprocess.run(command, shell=True, cwd=ROOT, env=env, stdout=out, stderr=out)
    return ran.returncode == 0


def unit_tests_pass(name, log):
    """Runs the unit tests called `name` on the copy as it is now."""
    cargo = os.environ.get("CARGO", "cargo").split()
    with open(log, "a") as out:
        ran = subprocess.run([*cargo, "test", "-p", "blitzgen", "--lib", name], cwd=TREE, stdout=out, stderr=out)
    return ran.returncode == 0


def plant(patch):
    """Builds the compiler with the bug. Returns its directory, or a verdict and why."""
    sync()
    # `patch`, since `git apply` in a directory of no repository skips files in silence.
    applied = subprocess.run(
        ["patch", "-p1", "--no-backup-if-mismatch", "-r", "-", "-i", str(patch)],
        cwd=TREE, capture_output=True, text=True,
    )
    if applied.returncode != 0:
        return None, ("DID NOT APPLY", applied.stdout.strip().splitlines()[-1])
    binaries, error = build(patch.stem)
    return binaries, error and ("DID NOT BUILD", error)


def settled(result):
    """A future that already has its result, for a check that had to run in the copy."""
    future = Future()
    future.set_result(result)
    return future


def judge(command, passes_without, passes_with, log):
    if not passes_without.result():
        return "BROKEN CHECK", command
    if passes_with.result():
        return "MISSED", command
    return "caught", f"{command}, see {log}"


def main():
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(__doc__)
        return 0
    patches = [Path(arg).resolve() for arg in sys.argv[1:]]
    absent = [str(patch) for patch in patches if not patch.is_file()]
    if absent:
        print(f"no such patch: {' '.join(absent)}")
        return 2
    patches = patches or sorted((ROOT / "tests/plants").glob("*.patch"))
    # Held until the process ends: a second run would build over this one's copy.
    COPY.mkdir(parents=True, exist_ok=True)
    lock = open(COPY / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    shutil.rmtree(COPY / "bin", ignore_errors=True)
    sync()
    sound, error = build("sound")
    if sound is None:
        print(f"the working tree does not build: {error}")
        return 1
    # One tree, so the builds go one after another. The checks do not need it.
    missed = 0
    with ThreadPoolExecutor(LANES) as lanes:
        without, planted = {}, []
        for patch in patches:
            kind, command = re.search(r"^(check|unit): (.+)", patch.read_text(), re.M).groups()
            if kind == "unit" and command not in without:
                sync()
                without[command] = settled(unit_tests_pass(command, sound / "check.log"))
            binaries, problem = plant(patch)
            if problem:
                missed += 1
                print(f"{problem[0]:14} {patch.stem}: {problem[1]}", flush=True)
                continue
            if kind == "unit":
                passes = unit_tests_pass(command, binaries / "check.log")
                planted.append((patch, f"unit tests {command}", binaries, settled(passes)))
                without[f"unit tests {command}"] = without[command]
                continue
            if command not in without:
                without[command] = lanes.submit(check_passes, command, sound)
            planted.append((patch, command, binaries, lanes.submit(check_passes, command, binaries)))
        for patch, command, binaries, passes_with in planted:
            log = binaries / "check.log"
            verdict, detail = judge(command, without[command], passes_with, log)
            missed += verdict != "caught"
            print(f"{verdict:14} {patch.stem}: {detail}", flush=True)
    sync()
    print(f"{len(patches)} planted, {missed} not caught")
    return missed > 0


if __name__ == "__main__":
    sys.exit(main())
