#!/usr/bin/env bash
# How fast programs that are not ours run, in cycles, against gcc and clang -O2.
#
#   bash tests/run_outside_perf.sh build [name...]    # all three builds of each
#   bash tests/run_outside_perf.sh time [name...]     # the ranking, on a machine of its own
#
# The sources are those of `run_outside.sh`, whose `--fetch` gets them. All compilers get one
# preprocessed text, with the headers of `tests/outside/include`. gcc and clang know the
# functions of the C library in it all the same.
#
# Each driver takes the number of rounds as its third argument. `build` picks as many as take
# gcc's build about a third of a second, and checks that all of them print the same.
#
# Environment: OUTSIDE as for run_outside.sh, PERF_LEVEL (-O1), PERF_CC ("gcc clang"), RUNS (5),
# BLITZ_CPU and REF_FLAGS (`-march=x86-64-v3`) for another processor, and BUILT, where the
# programs go (~/.cache/blitz-perf/outside).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"
. "$ROOT/tests/outside/units.sh"
export OUTSIDE="${OUTSIDE:-$HOME/.cache/blitz-outside}"
export BUILT="${BUILT:-$HOME/.cache/blitz-perf/outside}"
export PERF_LEVEL="${PERF_LEVEL:--O1}" PERF_CC="${PERF_CC:-gcc clang}" REF_FLAGS="${REF_FLAGS:-}"
# Those that take a number of rounds. The others are done too soon to time.
PROGRAMS="bzip2 cjson coremark kissfft lodepng lz4 miniz minimp3 monocypher qbe quickjs sqlite \
    stb_image tweetnacl wren yyjson zlib zstd"

if [ "${1:-}" = --build-one ]; then
    name="$2"
    work="$BUILT/$name"
    mkdir -p "$work"
    rm -f "$work/rounds"
    give_up() {
        echo "$name: $1"
        head -3 "$work/said"
        exit 0
    }
    outside_units "$ROOT/tests/outside/$name.c" "$work" || give_up "does not preprocess"
    objects=()
    for unit in "${units[@]}"; do
        limited 200 "$TINYC" "$unit.c" "$PERF_LEVEL" -c -o "$unit.o" >"$work/said" 2>&1 \
            || give_up "blitz does not compile it"
        objects+=("$unit.o")
    done
    "$CC" -no-pie "${objects[@]}" -o "$work/blitz" -lm 2>"$work/said" || give_up "does not link"
    for cc in $PERF_CC; do
        # shellcheck disable=SC2086 -- REF_FLAGS is a list of flags.
        "$cc" -O2 $REF_FLAGS -w -no-pie "${units[@]/%/.c}" -o "$work/$cc" -lm 2>"$work/said" \
            || give_up "$cc refuses it"
    done
    reference="$work/${PERF_CC%% *}"
    rounds=1
    while :; do
        start=$(date +%s%N)
        limited 60 "$reference" 1 2 $rounds >"$work/expected"
        took=$((($(date +%s%N) - start) / 1000000))
        [ $took -ge 300 ] || [ $rounds -ge 100000 ] && break
        rounds=$((rounds * (300 / (took + 1) + 2)))
    done
    for exe in blitz $PERF_CC; do
        limited 60 "$work/$exe" 1 2 $rounds >"$work/found"
        cmp -s "$work/expected" "$work/found" || give_up "$exe prints something else"
    done
    rm -f "$work/expected" "$work/found"
    echo $rounds >"$work/rounds"
    echo "$name: $rounds rounds"
    exit 0
fi

what="${1:-}"
[ $# -gt 0 ] && shift
[ $# -gt 0 ] && PROGRAMS="$*"
case "$what" in
    build)
        need "$TINYC" tinyc
        # shellcheck disable=SC2086 -- the names are a list.
        printf '%s\n' $PROGRAMS | xargs -P "$JOBS" -n1 bash "$0" --build-one
        ;;
    time)
        printf '%-12s %14s %6s' program cycles IPC
        for cc in $PERF_CC; do printf ' %9s %7s' "vs $cc" "instr"; done
        printf '\n'
        for name in $PROGRAMS; do
            work="$BUILT/$name"
            [ -f "$work/rounds" ] || continue
            exes=("$work/blitz")
            for cc in $PERF_CC; do exes+=("$work/$cc"); done
            python3 "$ROOT/tests/cycles.py" --runs "${RUNS:-5}" "${exes[@]}" -- 1 2 "$(cat "$work/rounds")" \
                | awk -v name="$name" '
                    NR == 1 { cycles = $1; instr = $2; printf "%-12s %14d %6.2f", name, $1, $2 / $1 }
                    NR > 1 { printf "    x%.3f  x%.2f", cycles / $1, instr / $2 }
                    $3 { bad = 1 }
                    END { print bad ? "  disturbed" : "" }'
        done | tee "$BUILT/ranking"
        awk -v names="$PERF_CC" '
            { for (i = 4; i <= NF; i += 2) if ($i ~ /^x/) { sum[i] += log(substr($i, 2)); n[i]++ } }
            END { split(names, cc, " ")
                  for (i = 4; i in n; i += 2) printf "geomean vs %s: x%.3f over %d\n", cc[i / 2 - 1], exp(sum[i] / n[i]), n[i] }
        ' "$BUILT/ranking"
        ;;
    *)
        sed -n '2,6p' "$0"
        exit 2
        ;;
esac
