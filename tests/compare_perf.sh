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
# kernel; read a change inside that as noise.  Logs are kept under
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

r=1
while [ "$r" -le "$ROUNDS" ]; do
    for side in ref new; do
        PERF_CC=' ' TINYC="$OUT/tinyc-$side" bash "$SCRIPT_DIR/run_perf.sh" --raw \
            > "$OUT/$side-$r.log" 2>&1
    done
    r=$((r + 1))
done

awk '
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
            printf "%-22s %+7.2f%%\n", p, d
            logsum += log(v / r); n++
            if (d < 0) faster++; else if (d > 0) slower++
        }
        if (n) printf "geomean %+.2f%%  faster %d  slower %d  of %d\n", (exp(logsum / n) - 1) * 100, faster, slower, n > summary
    }
' summary="$OUT/summary" "$OUT"/ref-*.log "$OUT"/new-*.log | sort -k2,2g | tee "$OUT/kernels"
cat "$OUT/summary"
