#!/bin/bash
# Searches for wrong code in places the gates do not look. Run on request, for as long
# as there is time for. Never part of `gates.sh`, whose job is to be quick and to give
# the same answer for the same compiler.
#
# Stops at the first batch that finds something, or when the time is up.
#
#   bash tests/hunt.sh [minutes]            everything below, sharing the time (default 10)
#   bash tests/hunt.sh [minutes] programs   random C programs, by what they print
#   bash tests/hunt.sh [minutes] passes     the same kind of program, interpreted before
#                                           and after every pass (`BLITZ_VERIFY=run`)
#   bash tests/hunt.sh [minutes] ir         random IR no C program gives, the same way
#   bash tests/hunt.sh [minutes] bytes      a few operations on two bytes, over all 65536
#                                           pairs of them: the rewrite rules one by one
#
# Every run starts from seeds no run has used, but for the batch the last one stopped at.
# That one is run again, which is the check that the bug is fixed.
#
# What it finds is kept in ~/.cache/blitz-hunt/found/, one file per finding, and the
# summary groups findings that fail the same way. Save one into tests/fuzz/corpus/ to
# make it part of the gates, and delete it from found/ once it is fixed. The next seed is
# kept beside it, so every run covers new programs; delete `next-seed` to start over.
#
# Exits nonzero when this run found something.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE="${HUNT_DIR:-$HOME/.cache/blitz-hunt}"
FOUND="$STATE/found"
MINUTES="${1:-10}"
WHAT="${2:-all}"
SHAPES="mixed args pressure state index mask"
# Programs of one shape per round: large enough to keep every core busy, small enough
# that a round ends close to the time asked for.
BATCH=300

case "$MINUTES" in
    ''|*[!0-9]*) echo "usage: hunt.sh [minutes] [all|programs|passes|ir|bytes]" >&2; exit 2 ;;
esac
case "$WHAT" in
    all|programs|passes|ir|bytes) ;;
    *) echo "usage: hunt.sh [minutes] [all|programs|passes|ir|bytes]" >&2; exit 2 ;;
esac

. "$ROOT/tests/lib.sh"
IRFUZZ="${IRFUZZ:-$ROOT/target/$PROFILE/irfuzz}"
need "$TINYC" tinyc
need "$IRFUZZ" blitztest
# The compiler under test is a copy, so that a build during a long hunt does not swap it.
mkdir -p "$FOUND" "$STATE/tmp"
export TMPDIR="$STATE/tmp"
RUN="$(mktemp -d "$TMPDIR/run_XXXXXX")"
trap 'rm -rf -- "${RUN:?}"' EXIT
cp "$TINYC" "$RUN/tinyc"
TINYC="$RUN/tinyc"
cp "$IRFUZZ" "$RUN/irfuzz"
export RUN FOUND TINYC ROOT

found=0

# A compiler that allocates without end fails on its own instead of taking the machine
# down with it. In kilobytes; one gigabyte of it is the interpreter's stack.
ulimit -v $((2 * 1024 * 1024))

# The first seed of a kind no run has used, and moving it on.
next_seed() { cat "$STATE/next-seed$1" 2>/dev/null || echo 10001; }

hunt_programs() {
    local deadline=$1 seed total=0
    seed="$(cat "$STATE/next-seed" 2>/dev/null || echo 10001)"
    local first=$seed
    while [ "$(date +%s)" -lt "$deadline" ]; do
        for shape in $SHAPES; do
            local log="$RUN/log" failed
            FIRST=$seed bash "$ROOT/tests/fuzz/run_fuzz.sh" "$BATCH" "$shape" \
                > "$log" 2>&1 < /dev/null
            total=$((total + BATCH))
            # A failure names its source on the line after it.
            grep -A3 '^FAIL ' "$log" > "$RUN/fails"
            for failed in $(grep -oE "/[^ ]*/p$shape[0-9]+\.c" "$RUN/fails" | sort -u); do
                local name="${failed##*/p}"
                grep -F -B1 -A2 "$failed" "$log" | grep -vE '^(--)?$' > "$FOUND/${name%.c}.txt"
                cp "$failed" "$FOUND/$name"
                found=$((found + 1))
                printf '\n  %s: %s\n' "$FOUND/$name" "$(head -1 "$FOUND/${name%.c}.txt")"
            done
            if ! grep -q ' programs (' "$log"; then
                echo "the $shape sweep did not finish:"; tail -5 "$log"; found=$((found + 1))
            fi
            if [ "$found" -gt 0 ]; then
                break 2
            fi
        done
        seed=$((seed + BATCH))
        echo "$seed" > "$STATE/next-seed"
        printf '\rprograms: %d checked, %d found ' "$total" "$found"
    done
    printf '\rprograms: %d checked (from seed %d), %d found\n' "$total" "$first" "$found"
}

# One program of one shape at both levels under the interpreter.
interpret_one() {
    local shape=$1 seed=$2 src level
    src="$RUN/pass$shape$seed.c"
    generate_program "$shape" "$seed" "$src" || return 0
    for level in -O1 -O0; do
        if ! BLITZ_VERIFY=run BLITZ_VERIFY_SEED=$seed timeout 60 "$TINYC" "$src" "$level" -c \
            -o "$src.o" > "$src.log" 2>&1; then
            cp "$src" "$FOUND/passes-$shape$seed.c"
            { echo "FAIL passes seed $seed: $shape $level $(grep -m1 -oE \
                "BLITZ_VERIFY: stage '[^']*'|panicked at.*|error.*" "$src.log" | cut -c1-120)"
              grep -v '^stack backtrace' "$src.log" | head -20 | cut -c1-2000
            } > "$FOUND/passes-$shape$seed.txt"
            break
        fi
    done
    rm -f -- "$src" "$src.o" "$src.log"
}
export -f interpret_one generate_program

count_findings() { find "$FOUND" -name '*.txt' | wc -l; }

# `<kind> <deadline> <seeds per job>`: jobs over fresh seeds until the time is up.
# Findings are counted by what appears in found/.
hunt_seeds() {
    local kind=$1 deadline=$2 per=$3 seed first total=0 before new=0
    seed="$(next_seed "-$kind")"
    first=$seed
    before="$(count_findings)"
    while [ "$(date +%s)" -lt "$deadline" ]; do
        local step=$((per * JOBS))
        if [ "$kind" = passes ]; then
            step=$per
            for shape in $SHAPES; do
                seq "$seed" $((seed + per - 1)) | sed "s/^/$shape /"
            done | xargs -P "$JOBS" -L 1 bash -c 'interpret_one "$0" "$1"'
            total=$((total + per * $(echo "$SHAPES" | wc -w)))
        else
            local mode=""
            if [ "$kind" = bytes ]; then
                mode=bytes
            fi
            seq "$seed" "$per" $((seed + per * JOBS - 1)) \
                | xargs -P "$JOBS" -I{} "$RUN/irfuzz" $mode {} "$per" "$FOUND"
            total=$((total + per * JOBS))
        fi
        new=$(($(count_findings) - before))
        if [ "$new" -gt 0 ]; then
            break
        fi
        seed=$((seed + step))
        echo "$seed" > "$STATE/next-seed-$kind"
    done
    found=$((found + new))
    echo "$kind: $total checked (from seed $first), $new found"
}

start="$(date +%s)"
hunt() {
    case "$1" in
        programs) hunt_programs "$2" ;;
        passes) hunt_seeds passes "$2" 50 ;;
        ir) hunt_seeds ir "$2" 100 ;;
        bytes) hunt_seeds bytes "$2" 10 ;;
    esac
}
if [ "$WHAT" = all ]; then
    at=$start
    for what in programs passes ir bytes; do
        at=$((at + MINUTES * 15))
        hunt "$what" "$at"
        if [ "$found" -gt 0 ]; then
            break
        fi
    done
else
    hunt "$WHAT" "$((start + MINUTES * 60))"
fi

if [ "$found" -gt 0 ]; then
    echo
    echo "by the way they fail:"
    # What failed and how, without the seed, the paths, the thread and the values.
    cat "$FOUND"/*.txt 2>/dev/null \
        | grep -E '^FAIL|panicked' \
        | sed -E 's/^FAIL ([a-z]+) seed [0-9]+: /\1: /; s/\([0-9]+\) //; s/printed .*/printed the wrong answer/' \
        | sort | uniq -c | sort -rn
    echo "kept in $FOUND"
fi
[ "$found" -eq 0 ]
