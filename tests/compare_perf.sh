#!/usr/bin/env bash
# Did a change make the emitted code faster?  Cycles of two compilers over the
# `live` kernels, kernel by kernel.
#
#   bash tests/compare_perf.sh <ref-tinyc> [new-tinyc] [rounds]
#   KERNELS="hash_mix byte_copy" bash tests/compare_perf.sh ...   # a subset
#
# `new-tinyc` defaults to target/$PROFILE/tinyc, `rounds` to 2.  Copy the
# reference binary somewhere stable first (a build replaces target/ in place).
#
# Rounds are interleaved -- ref, new, ref, new -- so drift in the machine's
# state lands on both sides, and each kernel's count is the minimum over its
# rounds: noise only ever adds cycles, so the minimum is the closest a run gets
# to the code's own cost.  Each round is `run_perf.sh --raw` with no reference
# compiler, which times blitz alone.
#
# Prints the per-kernel change sorted best first, then the geometric mean and
# how many kernels moved each way.  Run-to-run variation is about 1% per
# kernel for most, but `sort_search` and `pointer_chase` have measured 3% to
# 4% apart on byte-identical code; read a change inside that as noise.  A
# kernel whose emitted code did not change at all is marked `same code`, so
# its number is the noise floor rather than a result.  Logs are kept under
# $CACHE_DIR/blitz-perf-compare/<time>/ (default ~/.cache), whose path is
# printed first.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROFILE="${PROFILE:-checked}"

if [ $# -lt 1 ]; then
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
REF="$1"
NEW="${2:-$ROOT/target/$PROFILE/tinyc}"
ROUNDS="${3:-2}"
for bin in "$REF" "$NEW"; do
    if [ ! -x "$bin" ]; then
        echo "no executable tinyc at $bin" >&2
        exit 2
    fi
done

OUT="${CACHE_DIR:-$HOME/.cache}/blitz-perf-compare/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
cp "$REF" "$OUT/tinyc-ref"
cp "$NEW" "$OUT/tinyc-new"
echo "logs: $OUT"

# Kernels whose code the two compilers emit identically, by disassembly of
# `.text`: whatever they measure is the machine, not the change.
: > "$OUT/same-code"
for file in "$ROOT"/tests/lit/live/*.c; do
    name="$(basename "$file" .c)"
    if [ -n "${KERNELS:-}" ] && ! [[ " $KERNELS " == *" $name "* ]]; then
        continue
    fi
    for side in ref new; do
        "$OUT/tinyc-$side" "${PERF_LEVEL:--O1}" "$file" -o "$OUT/$name.$side" >/dev/null 2>&1 \
            && objdump -d --no-show-raw-insn -j .text "$OUT/$name.$side" | tail -n +3 \
                > "$OUT/$name.$side.s"
    done
    if [ -s "$OUT/$name.ref.s" ] && cmp -s "$OUT/$name.ref.s" "$OUT/$name.new.s"; then
        echo "$name.c" >> "$OUT/same-code"
    fi
    rm -f "$OUT/$name.ref" "$OUT/$name.new" "$OUT/$name.ref.s" "$OUT/$name.new.s"
done

r=1
while [ "$r" -le "$ROUNDS" ]; do
    for side in ref new; do
        PERF_CC=' ' TINYC="$OUT/tinyc-$side" bash "$SCRIPT_DIR/run_perf.sh" --raw \
            > "$OUT/$side-$r.log" 2>&1
    done
    r=$((r + 1))
done

awk '
    FILENAME ~ /same-code$/ { same[$1] = 1; next }
    # program  cycles  IPC   -- one line per kernel in each --raw log
    FNR == 1 { side = (FILENAME ~ /\/ref-[0-9]+\.log$/) ? "ref" : "new" }
    $1 ~ /\.c$/ && $2 ~ /^[0-9]+$/ {
        k = side SUBSEP $1
        if (!(k in best) || $2 < best[k]) best[k] = $2
        names[$1] = 1
    }
    END {
        n = 0; logsum = 0; faster = 0; slower = 0
        for (p in names) {
            r = best["ref", p]; v = best["new", p]
            if (r == "" || v == "") { printf "%-22s %s\n", p, "(missing on one side)"; continue }
            d = (v - r) / r * 100
            printf "%-22s %+7.2f%%%s\n", p, d, (p in same) ? "   same code" : ""
            logsum += log(v / r); n++
            if (d < 0) faster++; else if (d > 0) slower++
        }
        if (n) printf "geomean %+.2f%%  faster %d  slower %d  of %d\n", (exp(logsum / n) - 1) * 100, faster, slower, n > summary
    }
' summary="$OUT/summary" "$OUT/same-code" "$OUT"/ref-*.log "$OUT"/new-*.log | sort -k2,2g | tee "$OUT/kernels"
cat "$OUT/summary"
