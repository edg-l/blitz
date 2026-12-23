#!/bin/sh
# Can a debugger find its way out of every instruction?
#
# Compiles each program at -O0 and -O1 and steps through it in gdb with
# tests/unwind_step.py, which checks the frame the unwind tables lead to against what
# the registers held at the call.
#
#   bash tests/run_unwind.sh [file...]     (default: tests/lit/functions and tests/lit/edge)
#
#   STEPS=N   instructions to run in each program (default 4000)
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"

if [ "$1" = "--one" ]; then
    dir="$(mktemp -d)"
    trap 'rm -rf "$dir"' EXIT
    NAKED="$(sed -n 's/^__attribute__((naked)).*[ *]\([a-z_0-9]*\)(.*) *{.*/\1/p' "$2")"
    export NAKED
    for level in -O0 -O1; do
        name="${2#"$ROOT"/} $level"
        if ! "$TINYC" "$2" "$level" -o "$dir/prog" 2> /dev/null; then
            echo "skip $name: does not compile"
            continue
        fi
        said="$(timeout 60 gdb -batch -nx -x "$ROOT/tests/unwind_step.py" \
            --args "$dir/prog" 2>&1 | grep -aE '^(unwind ok|UNWIND WRONG)' || true)"
        case "$said" in
            "unwind ok"*) echo "ok $name: $said" ;;
            *) echo "FAIL $name: ${said:-gdb gave no answer}" ;;
        esac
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
run_per_file "$ROOT/tests/run_unwind.sh" "$work"
cat "$work"/*.out > "$work/all"
grep '^FAIL' "$work/all" || true
awk '/^ok/ { ok++; steps += $(NF - 1) } /^FAIL/ { bad++ } /^skip/ { skip++ }
     END { printf "%d programs unwound from %d instructions, %d wrong, %d skipped\n", ok, steps, bad, skip
           exit bad > 0 || ok == 0 }' "$work/all"
