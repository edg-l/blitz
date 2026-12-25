#!/bin/sh
# Does code loaded into the running process work?
#
# Every C program under tests/lit is run from memory (`tinyc -run`) and as a linked program,
# at both levels, and has to print the same and leave with the same status. Programs of
# several files, and those with thread-local variables or constructors, which the loader
# refuses, are counted as skipped. So are the two that need what the loader does not have: a
# way for the unwinder through the code, and the symbols a linker defines for a section.
#
#   bash tests/run_memory.sh [file...]
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"

if [ "${1:-}" = --one ]; then
    file="$2"
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
    case "$file" in
    */functions/backtrace.c | */functions/sections.c) echo SKIP; exit 0 ;;
    esac
    if grep -q "EXTRA_FILE" "$file"; then
        echo SKIP
        exit 0
    fi
    for level in O0 O1; do
        if ! limited 60 "$TINYC" "-$level" "$file" -o "$work/linked" > /dev/null 2>&1; then
            echo SKIP
            continue
        fi
        want=0
        limited 20 "$work/linked" > "$work/want" 2> /dev/null < /dev/null || want=$?
        if [ "$want" = 124 ]; then
            echo SKIP
            continue
        fi
        got=0
        limited 60 "$TINYC" "-$level" -run "$file" > "$work/got" 2> "$work/why" < /dev/null || got=$?
        if grep -q "thread-local\|nothing would run" "$work/why"; then
            echo SKIP
        elif [ "$got" = "$want" ] && cmp -s "$work/want" "$work/got"; then
            echo PASS
        else
            echo "FAIL $file -$level: exit $got, linked $want: $(head -n 1 "$work/why")"
        fi
    done
    exit 0
fi

need "$TINYC" tinyc
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
if [ $# -gt 0 ]; then
    printf '%s\n' "$@" > "$work/files"
else
    find "$ROOT/tests/lit" -name '*.c' | sort > "$work/files"
fi
run_per_file "$0" "$work"
cat "$work"/*.out > "$work/report"
grep '^FAIL' "$work/report" || true
count() { grep -c "^$1" "$work/report" || true; }
echo "$(count PASS) programs run from memory as when linked, $(count FAIL) wrong, $(count SKIP) skipped"
[ "$(count FAIL)" = 0 ] && [ "$(count PASS)" != 0 ]
