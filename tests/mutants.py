#!/usr/bin/env python3
"""Which of the compiler's checks could be deleted without a test noticing?

    python3 tests/mutants.py [minutes] [path substring...]

Copies the repo to ~/.cache/blitz-mutants/, and there wraps every single-line condition
of the passes in a switch that an environment variable throws: a guard that lets code
through always does, a guard that turns it away never does. One build holds all of them.

A first run over the test programs records which conditions came out the other way at
least once, and in which programs. A condition that never did is one no test exercises,
and is listed as such. The others are switched one at a time on the programs that
reach them, until a program miscompiles, crashes the compiler, or prints something else.

Unit tests are not run, so look for one before writing another. What survives is of two
kinds, which only reading tells apart: a check whose absence
costs speed, and one whose absence is a miscompile nobody would have seen. The second
kind wants a program of its own under tests/, or a new shape in a generator.

A compiler with a check missing may allocate without end. Each process is held to
PROCESS_GB of address space and the whole run to RUN_GB of memory, in a systemd scope of
its own so that running out of it kills nothing else.

Run on request. Conditions already judged are skipped until the line changes; delete
~/.cache/blitz-mutants/done.json to start over. CARGO="cargo gc" is honoured.
"""

import collections
import concurrent.futures as futures
import hashlib
import json
import os
import random
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("MUTANTS_DIR", Path.home() / ".cache/blitz-mutants"))
COPY = HOME / "repo"
WORK = HOME / "work"
JOBS = int(os.environ.get("JOBS", max(1, (os.cpu_count() or 4) // 2)))
CARGO = os.environ.get("CARGO", "cargo").split()
PASSES = ("src/compile/", "src/egraph/", "src/emit/", "src/regalloc/", "src/schedule/", "src/x86/")
# Not passes: printing, tests, the interpreter that does the judging, and prices.
SKIPPED = ("interp.rs", "ir_print.rs", "tests.rs", "dump.rs", "waste.rs", "cost.rs", "rule_interactions.rs")
# Generated programs per shape, and random IR functions, beside the lit tests.
GENERATED = 40
RANDOM_IR = 300
# A gigabyte of address space is the interpreter's stack.
PROCESS_GB = 2
RUN_GB = 6
# Programs a condition is switched on for before it counts as survived.
PROGRAMS_EACH = 30

SWITCH = r'''//! The switch `tests/mutants.py` wraps conditions in.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const SITES: usize = @SITES@;
static SEEN: [AtomicBool; SITES] = [const { AtomicBool::new(false) }; SITES];

fn config() -> &'static (Option<usize>, Option<String>) {
    static CONFIG: OnceLock<(Option<usize>, Option<String>)> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let site = std::env::var("BLITZ_MUTANT").ok().and_then(|s| s.parse().ok());
        (site, std::env::var("BLITZ_MUTANT_RECORD").ok())
    })
}

/// `condition`, or `forced` when `site` is the one switched.
#[inline(never)]
pub fn force(site: usize, forced: bool, condition: bool) -> bool {
    let (active, record) = config();
    if *active == Some(site) {
        return forced;
    }
    if condition != forced
        && let Some(path) = record
        && !SEEN[site].swap(true, Ordering::Relaxed)
    {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("open the record");
        file.write_all(format!("{site}\n").as_bytes()).expect("record");
    }
    condition
}
'''


def balanced(text):
    depth = 0
    for ch in re.sub(r"'.'|\"[^\"]*\"", "", text):
        depth += ch in "([{"
        depth -= ch in ")]}"
        if depth < 0:
            return False
    return depth == 0


def usable(condition):
    return (
        balanced(condition)
        and not re.search(r"\blet\b|=>|\?|//|is_enabled|debug_assert", condition)
        and condition not in ("true", "false")
    )


def find_condition(lines, i):
    """The condition on line `i` as (start, end, what to force it to), if it has one."""
    line = lines[i]
    following = lines[i + 1].strip() if i + 1 < len(lines) else ""
    if m := re.match(r"\s*(?:\} else )?if (.+) \{$", line):
        # A guard before leaving turns code away, any other lets it in.
        leaves = re.match(r"(return|continue|break)\b", following)
        return m.start(1), m.end(1), not leaves
    if m := re.match(r"\s*(?:\} else )?if (.+)$", line):
        if re.match(r"(&&|\|\|) ", following):
            return m.start(1), m.end(1), following.startswith("&&")
    if m := re.match(r"\s*(&&|\|\|) (.+?);?$", line):
        return m.start(2), m.end(2), m.group(1) == "&&"
    if m := re.search(r"\) if (.+) => ", line + " "):
        return m.start(1), m.end(1), True
    return None


def instrument(broken):
    """Copy the repo and wrap its conditions, except those `broken` names."""
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\n")
    sites = []
    for name in filter(None, listed):
        source = ROOT / name
        if not source.is_file():
            continue
        target = COPY / name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        if name.startswith(PASSES) and name.endswith(".rs") and not name.endswith(SKIPPED):
            lines = data.decode().split("\n")
            tests = next((i for i, l in enumerate(lines) if l.startswith("#[cfg(test)]")), len(lines))
            function = "?"
            for i in range(tests):
                if m := re.match(r"\s*(?:pub(?:\([a-z]+\))? )?(?:const )?fn (\w+)", lines[i]):
                    function = m.group(1)
                if lines[i].lstrip().startswith("//") or (found := find_condition(lines, i)) is None:
                    continue
                start, end, forced = found
                condition = lines[i][start:end]
                key = f"{name}:{function}:{condition}"
                if not usable(condition) or (name, i + 1) in broken:
                    continue
                site = len(sites)
                sites.append({"file": name, "line": i + 1, "fn": function, "key": key,
                              "condition": condition, "forced": forced})
                lines[i] = (f"{lines[i][:start]}crate::mutant::force({site}, {str(forced).lower()}, "
                            f"{condition}){lines[i][end:]}")
            data = "\n".join(lines).encode()
        elif name == "src/lib.rs":
            data = data.rstrip() + b"\n#[doc(hidden)]\npub mod mutant;\n"
        if not target.is_file() or target.read_bytes() != data:
            target.write_bytes(data)
    switch = SWITCH.replace("@SITES@", str(max(1, len(sites))))
    path = COPY / "src/mutant.rs"
    if not path.is_file() or path.read_text() != switch:
        path.write_text(switch)
    return sites


def build():
    """Build the instrumented copy, dropping conditions that do not compile wrapped."""
    broken = set()
    for _ in range(12):
        sites = instrument(broken)
        r = subprocess.run(
            [*CARGO, "build", "--profile", "checked", "-p", "tinyc", "-p", "blitztest", "--message-format=short"],
            cwd=COPY, capture_output=True, text=True, env={**os.environ, "RUSTFLAGS": "-Awarnings"},
        )
        if r.returncode == 0:
            return sites
        errors = {(f, int(l)) for f, l in re.findall(r"^(src/\S+?):(\d+):\d+: error", r.stderr, re.M)}
        if not errors - broken:
            sys.exit(f"the instrumented copy does not build:\n{r.stderr[-3000:]}")
        broken |= errors
    sys.exit("the instrumented copy does not build after dropping every condition it complained about")


def run(command, env, timeout):
    try:
        r = subprocess.run(command, capture_output=True, env={**os.environ, **env}, timeout=timeout)
        return r.returncode, r.stdout
    except subprocess.TimeoutExpired:
        return "timeout", b""


def compile_and_run(source, tag, env):
    """What a program does when compiled with `env`: ("compile", why) or ("ran", ...)."""
    exe = WORK / f"{tag}.exe"
    status, _ = run([COPY / "target/checked/tinyc", source, "-O1", "-o", exe], {"BLITZ_VERIFY": "1", **env}, 20)
    if status != 0:
        return ("compile", status), None
    # The code alone: the file also names the temporary object it was linked from.
    text = WORK / f"{tag}.text"
    run(["objcopy", "-O", "binary", "--only-section=.text", exe, text], {}, 20)
    code = hashlib.sha256(text.read_bytes()).digest()
    text.unlink(missing_ok=True)
    result = ("ran", *run([exe], {}, 10))
    exe.unlink(missing_ok=True)
    return result, code


def collect_programs():
    programs = [p for p in sorted((ROOT / "tests/lit").rglob("*.c"))
                if re.search(r"\bint main\(", p.read_text()) and "multifile" not in p.parts]
    programs += sorted((ROOT / "tests/fuzz/corpus/fixed").glob("*.c"))
    generated = WORK / "programs"
    generated.mkdir(exist_ok=True)
    wanted = []
    for shape in ("mixed", "args", "pressure", "state", "index", "mask", "tail", "sum", "cond", "pick", "float", "bits", "divide", "chain"):
        own = ROOT / f"tests/fuzz/gen_{shape}.py"
        generator = [own] if own.is_file() else [ROOT / "tests/fuzz/gen_c.py", "--shape", shape]
        wanted += [([sys.executable, *generator, "--seed", str(s), "--out", generated / f"{shape}{s}.c"],
                    generated / f"{shape}{s}.c") for s in range(1, GENERATED + 1)]
    with futures.ThreadPoolExecutor(JOBS) as pool:
        list(pool.map(lambda w: w[1].is_file() or run(w[0], {}, 60), wanted))
    return programs + [path for _, path in wanted if path.is_file()]


def record(programs):
    """Each program's own answer, and the conditions it makes a difference to."""
    baseline, reached = {}, collections.defaultdict(list)

    def one(job):
        i, program = job
        log = WORK / f"record{i}"
        log.unlink(missing_ok=True)
        env = {"BLITZ_MUTANT_RECORD": str(log)}
        if isinstance(program, int):
            status, _ = run([COPY / "target/checked/irfuzz", str(program), "1"], env, 60)
            answer = (status, None)
        else:
            answer = compile_and_run(program, f"base{i}", env)
        hits = {int(x) for x in log.read_text().split()} if log.is_file() else set()
        log.unlink(missing_ok=True)
        return program, answer, hits

    with futures.ThreadPoolExecutor(JOBS) as pool:
        for program, answer, hits in pool.map(one, enumerate(programs)):
            if answer[0] == 0 or (isinstance(answer[0], tuple) and answer[0][0] == "ran" and answer[0][1] != "timeout"):
                baseline[program] = answer
                for site in hits:
                    reached[site].append(program)
    return baseline, reached


def judge(site, programs, baseline):
    """("caught", by) or ("survived", programs whose code changed, programs tried)."""
    changed = 0
    env = {"BLITZ_MUTANT": str(site)}
    for program in programs:
        if isinstance(program, int):
            status, _ = run([COPY / "target/checked/irfuzz", str(program), "1"], env, 60)
            if status != 0:
                return "caught", f"random IR {program}"
            continue
        answer, code = compile_and_run(program, f"m{site}", env)
        if answer != baseline[program][0]:
            return "caught", program.name
        changed += code != baseline[program][1]
    return "survived", changed, len(programs)


def confine():
    """Start over inside a scope that holds the whole run to RUN_GB."""
    if os.environ.get("BLITZ_MUTANTS_CONFINED"):
        return
    if shutil.which("systemd-run") is None:
        sys.exit("systemd-run is needed to cap the memory of a deliberately broken compiler")
    os.execvpe("systemd-run", [
        "systemd-run", "--user", "--scope", "--quiet", "--collect",
        "-p", f"MemoryMax={RUN_GB}G", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
        sys.executable, os.path.abspath(__file__), *sys.argv[1:],
    ], {"XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}", **os.environ, "BLITZ_MUTANTS_CONFINED": "1"})


def main():
    args = sys.argv[1:]
    minutes = int(args.pop(0)) if args and args[0].isdigit() else 10
    if any(a.startswith("-") for a in args):
        sys.exit(__doc__)
    confine()
    started = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    COPY.mkdir(parents=True, exist_ok=True)
    sites = build()
    print(f"{len(sites)} conditions switchable, built in {time.time() - started:.0f}s", flush=True)
    resource.setrlimit(resource.RLIMIT_AS, (PROCESS_GB << 30, PROCESS_GB << 30))
    programs = collect_programs() + list(range(1, RANDOM_IR + 1))
    baseline, reached = record(programs)
    print(f"{len(baseline)} programs recorded after {time.time() - started:.0f}s", flush=True)

    done_path = HOME / "done.json"
    done = json.loads(done_path.read_text()) if done_path.is_file() else {}
    in_scope = [i for i, s in enumerate(sites) if not args or any(a in s["file"] for a in args)]
    never = [i for i in in_scope if i not in reached]
    todo = [i for i in in_scope if i in reached and sites[i]["key"] not in done]
    rng = random.Random(len(done))
    rng.shuffle(todo)
    deadline = started + minutes * 60

    def one(site):
        if time.time() > deadline:
            return site, None
        candidates = list(reached[site])
        random.Random(site).shuffle(candidates)
        # Random IR first: it is judged after every pass rather than by what is printed.
        candidates.sort(key=lambda p: not isinstance(p, int))
        ir = [p for p in candidates if isinstance(p, int)][: PROGRAMS_EACH // 2]
        c = [p for p in candidates if not isinstance(p, int)][: PROGRAMS_EACH - len(ir)]
        return site, judge(site, ir + c, baseline)

    counts = collections.Counter()
    with futures.ThreadPoolExecutor(JOBS) as pool:
        for site, verdict in pool.map(one, todo):
            if verdict is not None:
                counts[verdict[0]] += 1
                done[sites[site]["key"]] = verdict
    done_path.write_text(json.dumps(done, indent=0))

    report = []
    current = {s["key"]: s for i, s in enumerate(sites) if i in set(in_scope)}
    survived = [(done[k], s) for k, s in current.items() if k in done and done[k][0] == "survived"]
    describe = lambda s: (f"  {s['file']}:{s['line']} {s['fn']}: {s['condition']}"
                          f"   [always {str(s['forced']).lower()}]")
    report.append("SURVIVED, and the code changed (programs changed / tried):")
    for (_, changed, tried), s in sorted(survived, key=lambda x: (x[1]["file"], x[1]["line"])):
        if changed:
            report.append(f"{describe(s)}  {changed}/{tried}")
    report.append("\nSURVIVED, and no program's code changed:")
    report += [describe(s) for (_, changed, _), s in survived if not changed]
    report.append("\nNEVER MADE A DIFFERENCE in any program:")
    report += [describe(sites[i]) for i in never]
    (HOME / "report.txt").write_text("\n".join(report) + "\n")

    print(f"this run: {counts['caught']} caught, {counts['survived']} survived, "
          f"{len(todo) - sum(counts.values())} left to try")
    judged = [k for k in current if k in done]
    print(f"in all: {len(judged)} of {len(in_scope)} judged, {len(survived)} survived "
          f"({sum(1 for v, _ in survived if v[1])} of them changed some program's code), "
          f"{len(never)} never made a difference")
    print(f"report: {HOME / 'report.txt'}")


main()
