#!/usr/bin/env bash
# Programs that are not ours, compiled by tinyc and by cc: does each print the same?
#
#   bash tests/run_outside.sh             # all of tests/outside
#   bash tests/run_outside.sh sha256 qoi  # some of them
#   bash tests/run_outside.sh --fetch     # get the sources first
#
# The sources stay out of the repository. `--fetch` clones the commits `tests/outside/sources`
# names into OUTSIDE (default ~/.cache/blitz-outside). Without them there is nothing to
# check, which the harness says and passes.
#
# Each `tests/outside/<name>.c` includes the files it needs of them. Those that cannot be
# together in one it names on a `// WITH:` line, and each is compiled by itself. Both
# compilers get the same preprocessed text.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"
OUTSIDE="${OUTSIDE:-$HOME/.cache/blitz-outside}"
HERE="$ROOT/tests/outside"

if [ "${1:-}" = --one ]; then
    file="$2"
    name="$(basename "$file" .c)"
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
    fail() {
        echo "FAIL $name: $1"
        head -3 "$work/said"
        exit 0
    }
    # The driver, and the files that its `// WITH:` line names.
    sources=("$file")
    for source in $(sed -n 's|^// WITH: ||p' "$file"); do sources+=("$OUTSIDE/$source"); done
    units=()
    for source in "${sources[@]}"; do
        unit="$work/$(basename "$source" .c)"
        units+=("$unit")
        "$CC" -E -P -nostdinc '-D__builtin_expect(value, likely)=(value)' "-DOUTSIDE=\"$OUTSIDE\"" \
            -I "$HERE/include" -I "$HERE" -I "$OUTSIDE" "$source" \
            >"$unit.c" 2>"$work/said" || fail "does not preprocess"
    done
    "$CC" -O1 -w "${units[@]/%/.c}" -o "$work/expects" -lm 2>"$work/said" || fail "$CC refuses it"
    limited 60 "$work/expects" 1 2 >"$work/expected"
    wanted=$?
    for level in -O0 -O1; do
        for unit in "${units[@]}"; do
            limited 120 "$TINYC" "$unit.c" "$level" -c -o "$unit.o" >"$work/said" 2>&1 \
                || fail "$level does not compile"
        done
        "$CC" -no-pie "${units[@]/%/.o}" -o "$work/blitz" -lm 2>"$work/said" || fail "$level does not link"
        limited 60 "$work/blitz" 1 2 >"$work/found"
        got=$?
        [ $got -eq $wanted ] || fail "$level exits with $got, not $wanted"
        diff "$work/expected" "$work/found" >"$work/said" || fail "$level prints something else"
    done
    echo "ok   $name ($(cat "${units[@]/%/.c}" | wc -l) lines)"
    exit 0
fi

if [ "${1:-}" = --fetch ]; then
    shift
    grep -v '^#' "$HERE/sources" | while read -r name url commit; do
        [ "$(git -C "$OUTSIDE/$name" rev-parse HEAD 2>/dev/null)" = "$commit" ] && continue
        git init -q "$OUTSIDE/$name"
        git -C "$OUTSIDE/$name" fetch -q --depth 1 "$url" "$commit"
        git -C "$OUTSIDE/$name" checkout -q FETCH_HEAD
    done
fi
if [ ! -d "$OUTSIDE" ]; then
    echo "skipped: no sources in $OUTSIDE (--fetch gets them)"
    exit 0
fi
need "$TINYC" tinyc

dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
if [ $# -gt 0 ]; then
    printf "$HERE/%s.c\n" "$@"
else
    ls "$HERE"/*.c
fi >"$dir/files"
awk -v dir="$dir" '{ printf "%s/%04d.out|%s\n", dir, NR, $0 }' "$dir/files" \
    | SELF="$0" xargs -r -d '\n' -P "$JOBS" -n1 bash -c '
        bash "$SELF" --one "${1#*|}" >"${1%%|*}"
    ' _
cat "$dir"/*.out | tee "$dir/report"
total=$(wc -l <"$dir/files")
passed=$(grep -c '^ok' "$dir/report")
echo
echo "$total programs: $passed print what $CC's do, $((total - passed)) do not"
[ "$passed" -eq "$total" ]
