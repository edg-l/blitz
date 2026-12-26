#!/bin/sh
# Are the variables in the debug info true?
#
# Runs each program under gdb with tests/variables_seen.py, built by blitz and by the C
# compiler with -g -O0. At every stop of blitz's build, its variables have to be those of
# some stop of the other at the same line: the same names, the same types and the same
# values. The other is built twice, with uninitialized variables holding zeros and a
# pattern and the program at another address. A value that differs between the two is one
# no build has to agree on.
#
# Also fails when the program does something else with -g, since that keeps its variables
# in memory.
#
#   bash tests/run_variables.sh [file...]     (default: the lit tests in functions, edge,
#                                              arrays, types, pointers and csurface, and the
#                                              saved failures that pass by now)
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"

seen() {
    limited 60 gdb -batch -nx -x "$ROOT/tests/variables_seen.py" "$1" 2>&1 \
        | grep -aE '^(\{"at"|END|FAILED)' > "$2" || true
}

if [ "$1" = "--one" ]; then
    dir="$(mktemp -d)"
    trap 'rm -rf "$dir"' EXIT
    name="${2#"$ROOT"/}"
    # At fixed addresses, which gdb reads before the program is loaded.
    for init in zero pattern; do
        # The globals are elsewhere in one, for values made from their addresses.
        at=0x400000
        [ $init = zero ] || at=0x10000000
        if ! "$CC" -w -g -O0 -no-pie -Wl,-Ttext-segment=$at \
            -ftrivial-auto-var-init=$init "$2" -o "$dir/$init" -lm 2> /dev/null; then
            echo "skip $name: $CC does not compile it"
            exit 0
        fi
    done
    if ! "$TINYC" "$2" -O0 -o "$dir/plain" 2> /dev/null; then
        echo "skip $name: does not compile"
        exit 0
    fi
    if ! "$TINYC" "$2" -O0 -g -o "$dir/prog" 2> /dev/null; then
        echo "FAIL $name: does not compile with -g"
        exit 0
    fi
    for prog in plain prog; do
        st=0
        limited 20 "$dir/$prog" > "$dir/$prog.out" 2> /dev/null || st=$?
        echo "exit $st" >> "$dir/$prog.out"
    done
    if ! cmp -s "$dir/plain.out" "$dir/prog.out"; then
        echo "FAIL $name: does something else with -g"
        exit 0
    fi
    for init in zero pattern; do
        HITS=32 EVERY=1 seen "$dir/$init" "$dir/$init.seen"
    done
    seen "$dir/prog" "$dir/prog.seen"
    python3 - "$name" "$dir/zero.seen" "$dir/pattern.seen" "$dir/prog.seen" << 'PY'
import collections
import itertools
import json
import sys

name = sys.argv[1]


def stops(path):
    """What gdb printed, or None when it did not get to the end."""
    *lines, end = open(path, errors="replace").read().splitlines() or [""]
    return [json.loads(line) for line in lines] if end == "END" else None


zero, pattern, ours = map(stops, sys.argv[2:])


def pairs(zero, pattern):
    """The stops of the two builds side by side, or None when they do not run alike.

    They differ in the code that fills a variable where it is declared. So a stretch of
    stops at one line can be longer in one of them, at its start."""
    by_line = [
        [list(group) for _, group in itertools.groupby(stops, key=lambda stop: stop["at"])]
        for stops in (zero, pattern)
    ]
    if [group[0]["at"] for group in by_line[0]] != [group[0]["at"] for group in by_line[1]]:
        return None
    return [
        pair for a, b in zip(*by_line) for pair in zip(reversed(a), reversed(b))
    ]


paired = pairs(zero, pattern) if zero is not None and pattern is not None else None
if paired is None:
    print(f"skip {name}: the C compiler's two builds cannot be compared")
    sys.exit()
if ours is None:
    print(f"FAIL {name}: {open(sys.argv[4], errors='replace').read()[-200:] or 'gdb gave no answer'}")
    sys.exit()

# The states of each line, a value no build has to agree on being None.
real = collections.defaultdict(list)
for a, b in paired:
    other = b["variables"]
    state = {k: v if other.get(k) == v else None for k, v in a["variables"].items()}
    if state not in real[a["at"]]:
        real[a["at"]].append(state)


def wrong(state, other):
    """The variables in which a stop of ours differs from one of the other build."""
    names = state.keys() | other.keys()
    return {
        k for k in names
        if k not in state or k not in other or other[k] not in (None, state[k])
    }


compared = unknown = 0
for stop in ours:
    others = real.get(stop["at"])
    if others is None:
        unknown += 1
        continue
    state = stop["variables"]
    nearest = min(others, key=lambda other: len(wrong(state, other)))
    bad = wrong(state, nearest)
    if bad:
        shown = "; ".join(f"{k}: {state.get(k)}, not {nearest.get(k)}" for k in sorted(bad))
        print(f"FAIL {name}: at {stop['at']} {shown}"[:300])
        break
    compared += sum(nearest[k] is not None for k in state)
else:
    print(f"ok {name}: compared {compared} values at {len(ours)} stops, {unknown} not in the other")
PY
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
    for group in functions edge arrays types pointers csurface; do
        ls "$ROOT"/tests/lit/$group/*.c
    done > "$work/files"
    ls "$ROOT"/tests/fuzz/corpus/fixed/*.c >> "$work/files"
fi
run_per_file "$ROOT/tests/run_variables.sh" "$work"
cat "$work"/*.out > "$work/all"
grep -E '^FAIL' "$work/all" || true
awk '/^ok/ { n++; values += $4; stops += $7; unknown += $9 } /^FAIL/ { bad++ } /^skip/ { skip++ }
     END { printf "%d programs, %d values compared at %d stops, %d stops the other build does not have\n", n, values, stops, unknown
           printf "%d wrong, %d skipped\n", bad, skip
           exit bad > 0 || n == 0 }' "$work/all"
