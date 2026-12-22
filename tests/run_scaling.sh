#!/usr/bin/env bash
# Does compile time grow in step with the function?
#
#   bash tests/run_scaling.sh
#
# Compiles one function of N loops and one of 2N, and fails where the second takes more
# than LIMIT times the instructions. A pass that rebuilds a whole-function table for each
# loop is right, passes every other check, and is found here. Counting instructions makes
# the answer the same on a busy machine, and a ratio needs no baseline.
#
# Env: LOOPS (N, default 100), LIMIT (default 2.3), TINYC.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"
need "$TINYC" tinyc

loops=${LOOPS:-100}
limit=${LIMIT:-2.3}
if ! perf stat -e instructions:u true >/dev/null 2>&1; then
    echo "scaling: skipped, perf cannot count instructions here"
    exit 0
fi
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

program() {
    python3 - "$1" <<'PY'
import sys
bodies = [
    "a[i] = (a[i] + i * {k}) & 4095;",
    "if (a[i] > {k}) {{\n            s = s + a[i];\n        }}",
    "s = (s ^ a[(i * {k}) & 63]) + i;",
    "if (a[i] > {k}) {{\n            a[i] = s & 255;\n        }} else {{\n            s = s + {k};\n        }}",
]
print("extern int printf(char* fmt, ...);\nint main(int argc, char** argv) {\n    int a[64];\n    int s = argc;")
print("    for (int i = 0; i < 64; i = i + 1) {\n        a[i] = i * argc;\n    }")
for k in range(int(sys.argv[1])):
    body = bodies[k % len(bodies)].format(k=k % 61 + 3)
    print(f"    for (int i = 0; i < 64; i = i + 1) {{\n        {body}\n    }}")
print('    printf("%d\\n", s & 65535);\n    return 0;\n}')
PY
}

cost() {
    program "$1" >"$dir/$1.c"
    perf stat -x, -o "$dir/stat" -e instructions:u "$TINYC" "$dir/$1.c" -O1 -c -o "$dir/$1.o" || exit 1
    grep instructions "$dir/stat" | cut -d, -f1
}

one=$(cost "$loops") || { echo "scaling: the program does not compile"; exit 1; }
two=$(cost $((2 * loops))) || { echo "scaling: the program does not compile"; exit 1; }
python3 - "$loops" "$one" "$two" "$limit" <<'PY'
import sys
loops, one, two, limit = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
ratio = two / one
verdict = "ok" if ratio <= limit else "FAIL: something is rebuilt per loop, see tests/profile.sh"
print(f"scaling: {loops} to {2 * loops} loops takes x{ratio:.2f} the instructions (limit x{limit}) {verdict}")
sys.exit(ratio > limit)
PY
