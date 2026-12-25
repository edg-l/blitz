#!/usr/bin/env bash
# Every gate a change has to pass, one line of verdict each, as they finish.
#
#   bash tests/gates.sh           # the fast gates
#   bash tests/gates.sh --full    # also run_fuzz.sh and the verify-mode unit tests
#
#   CARGO="cargo gc"   how to run cargo (default `cargo`)
#   JOBS=N             processes per lane (default: a third of the cores, and two
#                      thirds for the fuzz sweep, which takes longest)
#
# After the build the gates run in lanes, side by side, each lane one gate after
# another. They test a copy of the binaries, so a build that starts meanwhile does not
# change what is being tested. A failing gate does not stop the run, so one pass shows
# every gate that is red, and the exit status is non-zero if any was. The exception is
# `build`: everything after it runs the binary it makes. Each gate's full
# output is kept under $CACHE_DIR/blitz-gates/<time>/<gate>.log (default
# ~/.cache), whose path is printed first -- read the log rather than re-running
# a gate to see why it failed. A gate still running after $GATE_LIMIT (default 20m) is
# stopped and fails. What it had started under `limited` ends by that limit.
#
# `codesize` is a gate only in the sense that a change it reports must be one
# you meant: `--check` exits non-zero on any increase, which is often the
# intended trade. Its summary line is the totals over the changed rows.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CARGO="${CARGO:-cargo}"
full=0
[ "${1:-}" = "--full" ] && full=1

OUT="${CACHE_DIR:-$HOME/.cache}/blitz-gates/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
echo "logs: $OUT"
cd "$ROOT" || exit 2

lane_jobs="${JOBS:-}"
. "$ROOT/tests/lib.sh"
third=$(((JOBS + 2) / 3))
export JOBS="${lane_jobs:-$third}"

# gate NAME SUMMARY-COMMAND -- COMMAND...
# Runs COMMAND with its output in NAME.log, then prints NAME, PASS or FAIL,
# and whatever SUMMARY-COMMAND makes of the log (it reads the log on stdin).
gate() {
    local name="$1" summary="$2" log status
    verdict=PASS
    shift 3
    log="$OUT/$name.log"
    timeout -k 10 "${GATE_LIMIT:-20m}" "$@" > "$log" 2>&1
    status=$?
    # Killed, when stopping it was not enough.
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
        echo "stopped: still running after ${GATE_LIMIT:-20m}" >> "$log"
    fi
    if [ "$status" -ne 0 ]; then
        verdict=FAIL
        echo "$name" >> "$OUT/failed"
    fi
    printf '%-14s %s  %s\n' "$name" "$verdict" "$(bash -c "$summary" < "$log" | tr '\n' ' ')"
}

# shellcheck disable=SC2086 -- CARGO is a command and its subcommand on purpose.
gate fmt 'true' -- $CARGO fmt --check
# Only lib.sh and this file may call `timeout`: `limited` also ends what ignores it.
gate limits 'cut -c1-100' -- bash -c '! grep -rnE "^[^#]*\\btimeout +(-|\"?\\$|[0-9])" \
    --include=*.sh --exclude=lib.sh --exclude=gates.sh tests'
gate clippy "grep -cE '^(warning|error)' | sed 's/\$/ diagnostics/'" -- \
    $CARGO clippy --all-targets --workspace -- -D warnings
gate build 'tail -1' -- $CARGO build --profile checked -p tinyc -p blitztest
if [ "$verdict" = FAIL ]; then
    echo "stopped: the remaining gates would test the previous binary"
    exit 1
fi
mkdir "$OUT/bin"
cp "$TINYC" "$BLITZTEST" "$OUT/bin/"
export TINYC="$OUT/bin/tinyc" BLITZTEST="$OUT/bin/blitztest"

unit_lane() {
    gate unit "awk '/^test result/ {p += \$4; f += \$6} END {print p \" passed, \" f \" failed\"}'" -- \
        $CARGO test --all-targets --workspace
    if [ "$full" = 1 ]; then
        gate unit-verify "awk '/^test result/ {f += \$6} END {print f \" failed\"}'" -- \
            env BLITZ_VERIFY=strict $CARGO test --all-targets --workspace
    fi
}

lit_lane() {
    gate lit 'tail -1' -- bash tests/lit/run_tests.sh
    gate diff "tail -2" -- bash tests/lit/run_diff.sh
    gate diff-v3 "tail -2" -- env BLITZ_CPU=x86-64-v3 bash tests/lit/run_diff.sh
    gate verify 'tail -1' -- env BLITZ_VERIFY=1 bash tests/lit/run_tests.sh
    gate verify-strict 'tail -1' -- env BLITZ_VERIFY=strict bash tests/lit/run_tests.sh
}

debugger_lane() {
    gate unwind 'tail -1' -- bash tests/run_unwind.sh
    gate lines 'tail -1' -- bash tests/run_lines.sh
    gate variables 'tail -1' -- bash tests/run_variables.sh
}

object_lane() {
    gate abi 'tail -1' -- bash tests/run_abi.sh
    gate library 'tail -1' -- bash tests/run_library.sh
    gate memory 'tail -1' -- bash tests/run_memory.sh
    gate kernel 'tail -1' -- bash tests/run_kernel.sh
    gate outside 'tail -1' -- bash tests/run_outside.sh
    gate corpus 'tail -1' -- env BLITZ_VERIFY=1 bash tests/fuzz/run_corpus.sh
    gate codesize 'grep -E "^(lit|bench|live|fuzz):" | awk "{printf \"%s %s changed  \", \$1, \$4}"' -- \
        bash tests/run_codesize.sh --check
    gate scaling 'tail -2' -- bash tests/run_scaling.sh
}

fuzz_lane() {
    gate fuzz 'grep -E "programs \\(" | sed -E "s/^([0-9]+) programs \\(([a-z]+)[^:]*: ([0-9]+) passed.*/\\2 \\3\\/\\1/"' -- \
        env JOBS="${lane_jobs:-$((2 * third))}" bash tests/fuzz/run_fuzz.sh
    # The shapes with the operations that instructions past the baseline are chosen for.
    local shape must
    for shape in exact bits cond mask index float; do
        case $shape in
            index) must="vec-ymm vec-outer-ymm" ;;
            *) must="" ;;
        esac
        gate "fuzz-v3-$shape" 'grep "programs ("' -- \
            env BLITZ_CPU=x86-64-v3 MUST_USE="$must" JOBS="${lane_jobs:-$((2 * third))}" bash tests/fuzz/run_fuzz.sh 300 "$shape"
    done
}

unit_lane &
lit_lane &
debugger_lane &
object_lane &
if [ "$full" = 1 ]; then
    fuzz_lane &
fi
wait
rm -r "$OUT/bin"

if [ -s "$OUT/failed" ]; then
    echo "failed: $(tr '\n' ' ' < "$OUT/failed")"
    exit 1
fi
