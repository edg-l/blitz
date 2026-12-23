#!/bin/sh
# Are the source lines in the debug info true?
#
# Runs each program under gdb with tests/lines_hit.py, built by blitz and by the C
# compiler with -g -O0. A line blitz says ran and the other does not is a failure at
# -O0. At -O1 it is only counted: a branch turned into a conditional move runs both of
# its sides. Lines missing from blitz are counted too, since one that computes what
# another already did, or a constant, has no code of its own. Also fails when -g
# changes the code.
#
#   bash tests/run_lines.sh [file...]     (default: tests/lit/functions and tests/lit/edge)
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"

lines_of() {
    timeout 60 gdb -batch -nx -x "$ROOT/tests/lines_hit.py" "$1" 2>&1 \
        | grep -aE '^(LINES|NO LINES)' | tail -1
}

if [ "$1" = "--one" ]; then
    dir="$(mktemp -d)"
    trap 'rm -rf "$dir"' EXIT
    name="${2#"$ROOT"/}"
    # At fixed addresses, which gdb reads before the program is loaded.
    if ! "$CC" -w -g -O0 -no-pie "$2" -o "$dir/cc" 2> /dev/null; then
        echo "skip $name: $CC does not compile it"
        exit 0
    fi
    want="$(lines_of "$dir/cc")"
    for level in -O0 -O1; do
        if ! "$TINYC" "$2" "$level" -g -o "$dir/prog" 2> /dev/null; then
            echo "skip $name $level: does not compile"
            continue
        fi
        "$TINYC" "$2" "$level" -o "$dir/plain"
        for prog in prog plain; do
            objcopy -O binary -j .text "$dir/$prog" "$dir/$prog.text"
        done
        if ! cmp -s "$dir/prog.text" "$dir/plain.text"; then
            echo "FAIL $name $level: -g changes the code"
            continue
        fi
        LEVEL="$level" NAME="$name" WANT="$want" GOT="$(lines_of "$dir/prog")" python3 - << 'PY'
import os

level, name, want, got = (os.environ[k] for k in ("LEVEL", "NAME", "WANT", "GOT"))
if not want.startswith("LINES"):
    print(f"skip {name} {level}: gdb gives no lines for the C compiler's program")
elif not got.startswith("LINES"):
    print(f"FAIL {name} {level}: {got or 'gdb gave no answer'}")
else:
    want, got = (set(map(int, s.split()[1:])) for s in (want, got))
    extra = sorted(got - want)
    verdict = "FAIL" if extra and level == "-O0" else "ok"
    print(f"{verdict} {name} {level}: ran {len(want)} found {len(want & got)} extra {extra}")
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
    ls "$ROOT"/tests/lit/functions/*.c "$ROOT"/tests/lit/edge/*.c > "$work/files"
fi
run_per_file "$ROOT/tests/run_lines.sh" "$work"
cat "$work"/*.out > "$work/all"
grep '^FAIL' "$work/all" || true
awk '/^ok/ { level = $3; sub(":", "", level); n[level]++; ran[level] += $5; found[level] += $7; if ($9 != "[]") extra[level]++ }
     /^FAIL/ { bad++ } /^skip/ { skip++ }
     END { for (level in n) printf "%s: %d programs, %d of %d lines found, %d with a line that did not run\n", level, n[level], found[level], ran[level], extra[level]
           printf "%d wrong, %d skipped\n", bad, skip
           exit bad > 0 || n["-O0"] == 0 }' "$work/all"
