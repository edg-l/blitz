#!/bin/sh
# Does position-independent code work?
#
# Builds tests/library/ as a shared library and a program that uses it, with the library or
# the program or both from blitz and the rest from cc, and compares what they print with cc's
# own. A library must not need its code patched when it is loaded.
#
#   bash tests/run_library.sh
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"
need "$TINYC" tinyc

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
src="$ROOT/tests/library"

# compile <how> <file> <object>: `how` is cc or a level of blitz.
compile() {
    case "$1" in
    cc) "$CC" -w -O1 -fPIC -c "$2" -o "$3" ;;
    fixed*) "$TINYC" "-${1#fixed-}" -c "$2" -o "$3" ;;
    *) "$TINYC" "-$1" -fPIC -c "$2" -o "$3" ;;
    esac
}

passed=0
failed=0
want=
# check <library's compiler> <program's compiler> <link flag>
check() {
    name="library $1, program $2 $3"
    compile "$1" "$src/library.c" "$work/library.o"
    compile "$2" "$src/program.c" "$work/program.o"
    if [ "$1" = cc ]; then
        "$CC" -shared "$work/library.o" -o "$work/libtest.so"
    else
        "$TINYC" "-$1" -fPIC -shared "$src/library.c" -o "$work/libtest.so"
    fi
    "$CC" "$3" -rdynamic "$work/program.o" "$work/libtest.so" -o "$work/program" "-Wl,-rpath,$work"
    st=0
    got="$(limited 10 "$work/program" 2>&1)" || st=$?
    got="$got (exit $st)"
    want="${want:-$got}"
    if readelf -d "$work/libtest.so" | grep -q TEXTREL; then
        got="$got, and its code is patched when it is loaded"
    fi
    if [ "$got" = "$want" ]; then
        passed=$((passed + 1))
    else
        failed=$((failed + 1))
        printf 'FAIL %s\n  expected: %s\n  got:      %s\n' "$name" "$want" "$got"
    fi
}

# The first is what the others have to print.
check cc cc -pie
for level in O0 O1; do
    check "$level" cc -pie
    check cc "$level" -pie
    check "$level" "$level" -pie
    check "$level" "fixed-$level" -no-pie
done
echo "$passed passed, $failed failed"
[ "$failed" -eq 0 ]
