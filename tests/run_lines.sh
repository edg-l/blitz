#!/bin/sh
# Are the source lines in the debug info true?
#
# Runs each program under gdb with tests/lines_hit.py, built by blitz and by the C
# compiler with -g -O0, and compares the lines each says ran and the calls gdb shows
# there. The calls that blitz inlined are real ones in the other build. Fails when
#
#   * a line of the -O0 build did not run in the other,
#   * a chain of calls gdb shows, at either level, was never on the other's stack, or
#   * -g changes the -O1 code, or stops either from compiling. At -O0 it keeps variables
#     in memory, and tests/run_variables.sh looks at what the program does.
#
# At -O1 an extra line is only counted: a branch turned into a conditional move runs both
# of its sides. Lines missing from blitz are counted too, since one that computes what
# another already did, or a constant, has no code of its own.
#
#   bash tests/run_lines.sh [file...]     (default: the lit tests in functions, edge
#                                          and inline)
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"

lines_of() {
    limited 60 gdb -batch -nx -x "$ROOT/tests/lines_hit.py" "$1" 2>&1 \
        | grep -aE '^(LINES|CALLS|NO LINES)' | tail -2
}

if [ "$1" = "--one" ]; then
    dir="$(mktemp -d)"
    trap 'rm -rf "$dir"' EXIT
    name="${2#"$ROOT"/}"
    # At fixed addresses, which gdb reads before the program is loaded.
    if ! "$CC" -w -g -O0 -no-pie "$2" -o "$dir/cc" -lm 2> /dev/null; then
        echo "skip $name: $CC does not compile it"
        exit 0
    fi
    want="$(ALL=1 lines_of "$dir/cc")"
    for level in -O0 -O1; do
        if ! "$TINYC" "$2" "$level" -o "$dir/plain" 2> /dev/null; then
            echo "skip $name $level: does not compile"
            continue
        fi
        if ! "$TINYC" "$2" "$level" -g -o "$dir/prog" 2> /dev/null; then
            echo "FAIL $name $level: does not compile with -g"
            continue
        fi
        for prog in prog plain; do
            objcopy -O binary -j .text "$dir/$prog" "$dir/$prog.text"
        done
        if [ "$level" = -O1 ] && ! cmp -s "$dir/prog.text" "$dir/plain.text"; then
            echo "FAIL $name $level: -g changes the code"
            continue
        fi
        LEVEL="$level" NAME="$name" WANT="$want" GOT="$(lines_of "$dir/prog")" python3 - << 'PY'
import os

level, name, want, got = (os.environ[k] for k in ("LEVEL", "NAME", "WANT", "GOT"))
def parse(printed):
    """The lines and the call chains, or None when gdb did not get to print them."""
    if not printed.startswith("LINES"):
        return None
    lines, calls = printed.splitlines()
    return set(map(int, lines.split()[1:])), set(calls.split()[1:])


if parse(want) is None:
    print(f"skip {name} {level}: gdb gives no lines for the C compiler's program")
elif parse(got) is None:
    print(f"FAIL {name} {level}: {got or 'gdb gave no answer'}")
else:
    (want, real), (got, shown) = parse(want), parse(got)
    extra, unreal = sorted(got - want), sorted(shown - real)
    inlined = sum("<" in chain for chain in shown)
    counts = f"ran {len(want)} found {len(want & got)} inlined {inlined}"
    # What runs on a line that did not run is no chain the other build could have had.
    if level == "-O1":
        unreal = [c for c in unreal if int(c.split("<")[0].split(":")[1]) not in extra]
    failed = unreal or (extra and level == "-O0")
    print(f"{'FAIL' if failed else 'ok'} {name} {level}: {counts} extra {extra} unreal {unreal}")
PY
    done
    exit 0
fi

need "$TINYC" tinyc
if ! command -v gdb > /dev/null; then
    echo "error: gdb is not installed" >&2
    exit 1
fi
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
if [ $# -gt 0 ]; then
    realpath "$@" > "$work/files"
else
    ls "$ROOT"/tests/lit/functions/*.c "$ROOT"/tests/lit/edge/*.c \
        "$ROOT"/tests/lit/inline/*.c > "$work/files"
fi
run_per_file "$ROOT/tests/run_lines.sh" "$work"
cat "$work"/*.out > "$work/all"
grep '^FAIL' "$work/all" || true
awk '/^ok/ { level = $3; sub(":", "", level); n[level]++; ran[level] += $5; found[level] += $7; inlined[level] += $9; if ($11 != "[]") extra[level]++ }
     /^FAIL/ { bad++ } /^skip/ { skip++ }
     END { for (level in n) printf "%s: %d programs, %d of %d lines found, %d inlined call chains, %d programs with a line that did not run\n", level, n[level], found[level], ran[level], inlined[level], extra[level]
           printf "%d wrong, %d skipped\n", bad, skip
           exit bad > 0 || n["-O0"] == 0 }' "$work/all"
