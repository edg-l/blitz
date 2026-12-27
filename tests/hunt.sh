#!/bin/bash
# Searches for wrong code in places the gates do not look. Run on request, for as long
# as there is time for. Never part of `gates.sh`, whose job is to be quick and to give
# the same answer for the same compiler.
#
# Stops at the first round that finds something, or when the time is up.
#
#   bash tests/hunt.sh [minutes] [programs|passes|ir|bytes|all]     (default 10, all)
#
# A round is a few seconds of each search:
#
#   programs   random C programs, by what they print
#   passes     the same kind of program, interpreted before and after every pass
#              (`BLITZ_VERIFY=run`)
#   ir         random IR no C program gives, the same way
#   bytes      a few operations on two bytes, over all 65536 pairs of them: the rewrite
#              rules one by one
#
# Three programs in four are compiled with `BLITZ_STRESS`, which makes the compiler choose
# differently, and two of them come from a generator with habits; see `vary` in
# tests/lib.sh. A finding names the `BLITZ_STRESS` it needs. `BLITZ_STRESS=<seed>:regs`
# and the like then say which choice brings it out (src/stress.rs).
#
# The round's number decides its seeds. It is kept between runs, so every run covers new
# programs, but for the round the last one stopped at. That one is run again, which is the
# check that the bug is fixed. Delete `next-round` to start over.
#
# What it finds is kept in ~/.cache/blitz-hunt/found/, one file per finding, and the
# summary groups findings that fail the same way. Save one into tests/fuzz/corpus/ to
# make it part of the gates, and delete it from found/ once it is fixed.
#
# Exits nonzero when this run found something.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE="${HUNT_DIR:-$HOME/.cache/blitz-hunt}"
FOUND="$STATE/found"
MINUTES="${1:-10}"
WHAT="${2:-all}"
SHAPES=(mixed args pressure state index mask tail sum cond pick float bits divide guard chain jump fields pun carried exact)

case "$MINUTES" in
    ''|*[!0-9]*) echo "usage: hunt.sh [minutes] [all|programs|passes|ir|bytes]" >&2; exit 2 ;;
esac
case "$WHAT" in
    all) SEARCHES="programs passes ir bytes" ;;
    programs|passes|ir|bytes) SEARCHES="$WHAT" ;;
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

# A compiler that has lost its way can allocate without end. Two gigabytes is far more
# than any of these needs.
ulimit -v $((2 * 1024 * 1024))

# Seeds of each search per round, sized so that one takes about as long as another. The
# seeds of a round start past every seed the gates use.
declare -A PER_ROUND=([programs]=150 [passes]=150 [ir]=$((50 * JOBS)) [bytes]=$JOBS)
first_seed() { echo $((100000 + $2 * ${PER_ROUND[$1]})); }

# <first seed> <count> <shape>
search_programs() {
    local log="$RUN/log" failed name
    VARY=1 FIRST=$1 bash "$ROOT/tests/fuzz/run_fuzz.sh" "$2" "$3" > "$log" 2>&1 < /dev/null
    # A failure names its source on the line after it.
    grep -A3 '^FAIL ' "$log" > "$RUN/fails"
    for failed in $(grep -oE "/[^ ]*/p$3[0-9]+\.c" "$RUN/fails" | sort -u); do
        name="${failed##*/p}"
        grep -F -B1 -A2 "$failed" "$log" | grep -vE '^(--)?$' > "$FOUND/${name%.c}.txt"
        cp "$failed" "$FOUND/$name"
    done
    if ! grep -q ' programs (' "$log"; then
        { echo "FAIL $3 seed $1: the sweep did not finish"; tail -5 "$log"; } > "$FOUND/$3$1.txt"
    fi
}

# One program of one shape at both levels under the interpreter.
interpret_one() {
    local shape=$1 seed=$2 src level
    src="$RUN/pass$shape$seed.c"
    vary "$seed"
    generate_program "$shape" "$seed" "$src" || return 0
    for level in -O1 -O0; do
        if ! limited 60 env BLITZ_VERIFY=run BLITZ_VERIFY_SEED=$seed \
            "$TINYC" "$src" "$level" -c -o "$src.o" > "$src.log" 2>&1; then
            cp "$src" "$FOUND/passes-$shape$seed.c"
            { echo "FAIL passes seed $seed: $shape $level $(grep -m1 -oE \
                "BLITZ_VERIFY: stage '[^']*'|panicked at.*|error.*" "$src.log" | cut -c1-120)"
              echo "BLITZ_STRESS=${BLITZ_STRESS:-} BLITZ_VERIFY=run BLITZ_VERIFY_SEED=$seed"
              grep -v '^stack backtrace' "$src.log" | head -20 | cut -c1-2000
            } > "$FOUND/passes-$shape$seed.txt"
            break
        fi
    done
    rm -f -- "$src" "$src.o" "$src.log"
}

# irfuzz over <count> seeds from <first>, in one process and under one stress seed.
irfuzz_some() {
    vary "$2"
    "$RUN/irfuzz" $1 "$2" "$3" "$FOUND"
}
export -f interpret_one irfuzz_some generate_program vary limited

search_passes() {
    seq "$1" $(($1 + $2 - 1)) | xargs -P "$JOBS" -I{} bash -c 'interpret_one "$0" "$1"' "$3" {}
}

search_irfuzz() {
    local per=$(($2 / JOBS))
    seq "$1" "$per" $(($1 + $2 - 1)) \
        | xargs -P "$JOBS" -I{} bash -c 'irfuzz_some "$0" "$1" "$2"' "$3" {} "$per"
}

count_findings() { find "$FOUND" -name '*.txt' | wc -l; }

round="$(cat "$STATE/next-round" 2>/dev/null || echo 1)"
first=$round
before="$(count_findings)"
found=0
declare -A checked spent
deadline=$(($(date +%s) + MINUTES * 60))
while [ "$found" -eq 0 ] && [ "$(date +%s)" -lt "$deadline" ]; do
    shape="${SHAPES[$((round % ${#SHAPES[@]}))]}"
    for what in $SEARCHES; do
        seed="$(first_seed "$what" "$round")"
        count=${PER_ROUND[$what]}
        began=$(date +%s%N)
        case "$what" in
            programs|passes) "search_$what" "$seed" "$count" "$shape" ;;
            ir) search_irfuzz "$seed" "$count" "" ;;
            bytes) search_irfuzz "$seed" "$count" bytes ;;
        esac
        checked[$what]=$((${checked[$what]:-0} + count))
        spent[$what]=$((${spent[$what]:-0} + ($(date +%s%N) - began) / 1000000))
    done
    found=$(($(count_findings) - before))
    if [ "$found" -eq 0 ]; then
        round=$((round + 1))
        echo "$round" > "$STATE/next-round"
    fi
done

echo "rounds $first to $round, $found found"
for what in $SEARCHES; do
    printf '  %-9s %7d checked in %4d s\n' "$what" "${checked[$what]:-0}" \
        $((${spent[$what]:-0} / 1000))
done
if [ "$found" -gt 0 ]; then
    echo
    echo "by the way they fail:"
    # What failed and how, without the seed, the paths, the thread and the values.
    cat "$FOUND"/*.txt 2>/dev/null \
        | grep -E '^FAIL|panicked' \
        | sed -E 's/^FAIL ([a-z]+) seed [0-9]+( BLITZ_STRESS=[0-9]+)?: /\1: /; s/\([0-9]+\) //; s/printed .*/printed the wrong answer/' \
        | sort | uniq -c | sort -rn
    echo "kept in $FOUND"
fi
[ "$found" -eq 0 ]
