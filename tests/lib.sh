# Shared by the test harnesses. Sourced, not executed, with ROOT set to the
# repository. POSIX sh, since half of them are.
#
# The default binaries are the `checked` profile: optimized with `debug_assertions`
# on. A debug blitz is ~10x slower and the assertions are what catch a broken
# internal invariant, so neither plain profile is the right one to test against.
# Build it with `cargo build --profile checked -p tinyc -p blitztest`.
#
# TINYC, BLITZTEST, PROFILE, CC and JOBS override what is set here.

PROFILE="${PROFILE:-checked}"
TINYC="${TINYC:-$ROOT/target/$PROFILE/tinyc}"
BLITZTEST="${BLITZTEST:-$ROOT/target/$PROFILE/blitztest}"
CC="${CC:-cc}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# need <binary> <package>: stops the harness when the binary is not there.
need() {
    if [ ! -x "$1" ]; then
        echo "error: no $1 (run 'cargo build --profile $PROFILE -p $2' first)" >&2
        exit 1
    fi
}

# run_per_file <script> <work dir>: runs `<script> --one <file>` for every line of
# <work dir>/files, JOBS at a time, each writing to a numbered <work dir>/NNNN.out.
# Reading those in order gives the same report whatever order the jobs finished in,
# and no job's lines land inside another's.
#
# Always succeeds. The verdicts are in the files, and a failing job makes xargs exit
# 123, which under `set -e` would end the harness before it reads any of them.
run_per_file() {
    # One placeholder carries both paths, and `|` is in neither.
    awk -v dir="$2" '{ printf "%s/%04d.out|%s\n", dir, NR, $0 }' "$2/files" \
        | SELF="$1" xargs -r -d '\n' -P "$JOBS" -n1 sh -c '
            sh "$SELF" --one "${1#*|}" > "${1%%|*}"
        ' _ || true
}

# vary <seed>: exports how the program of that seed is made and compiled. One in four
# is ordinary, one has the compiler choosing differently (`BLITZ_STRESS`, src/stress.rs)
# and two also have habits of their own (`SWARM`, tests/fuzz/swarm.py).
vary() {
    unset SWARM BLITZ_STRESS
    if [ $(($1 % 4)) -ge 1 ]; then
        export BLITZ_STRESS="$1"
    fi
    if [ $(($1 % 4)) -ge 2 ]; then
        export SWARM=1
    fi
}

# generate_program <shape> <seed> <out.c>: writes a random program, or fails when the
# seed gives none.
generate_program() {
    case "$1" in
        state|index|mask|tail|sum|cond)
            python3 "$ROOT/tests/fuzz/gen_$1.py" --seed "$2" --out "$3" ;;
        *)
            python3 "$ROOT/tests/fuzz/gen_c.py" --shape "$1" --seed "$2" --out "$3" ;;
    esac 2>/dev/null
}
