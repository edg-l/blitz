#!/usr/bin/env bash
# Does compile time grow in step with the function?
#
#   bash tests/run_scaling.sh
#
# Each shape is compiled at a small and at a large setting, and fails where the large one
# takes too many times the instructions.
#
#   loops   One function of 100 loops, and of 200. Finds a pass that rebuilds a
#           whole-function table for each loop.
#   blocks  500 statements that keep 40 values in use, as ten functions of one block, and
#           as one. Finds an allocator that goes over the function again for each point with
#           too many values. Doubling the block does not: the rounds have a limit, and it is
#           reached at both sizes. What a block costs depends on which values are in use
#           together, so this adds up six programs.
#   calls   300 functions that each call the next and one farther on, and 600. Finds a
#           module pass that walks the whole call graph again for each function.
#   branches  One function of 1500 branches over 12 variables, and of 3000. Finds a pass that
#           looks at every block for each block or edge, or at every value for each join.
#
#   checked   The same function at `-O0` under `BLITZ_VERIFY=1`. Finds a check that goes over
#           every value in a stack slot at each instruction.
#
# `explore_scaling.py --check` adds some two dozen shapes.
#
# These flaws give right code and pass every other check. Counting instructions makes the
# answer the same on a busy machine, and a ratio needs no baseline.
#
# Env: TINYC.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"
need "$TINYC" tinyc

if ! perf stat -e instructions:u true >/dev/null 2>&1; then
    echo "scaling: skipped, perf cannot count instructions here"
    exit 0
fi
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

loops() {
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

blocks() {
    python3 - "$1" "$2" <<'PY'
import random, sys
functions, rng = int(sys.argv[1]), random.Random(int(sys.argv[2]))
print("extern int printf(char* fmt, ...);")
for f in range(functions):
    names = ["a", "b"]
    print(f"__attribute__((noinline)) long f{f}(long a, long b) {{")
    for i in range(500 // functions):
        x, y = rng.choice(names[-40:]), rng.choice(names[-40:])
        print(f"    long v{i} = ({x} {rng.choice('+-^*')} {y}) + {rng.randrange(1, 99)};")
        names.append(f"v{i}")
    print("    return " + " ^ ".join(names[-40:]) + ";\n}")
total = " ^ ".join(f"f{f}(3, 5)" for f in range(functions))
print(f'int main() {{\n    printf("%ld\\n", {total});\n    return 0;\n}}')
PY
}

calls() {
    python3 - "$1" <<'PY'
import sys
count = int(sys.argv[1])
print("extern int printf(char* fmt, ...);")
for f in range(count + 8):
    print(f"int f{f}(int a);")
for f in range(count):
    print(f"__attribute__((noinline)) int f{f}(int a) {{ return f{f + 1}(a) ^ f{f + 7}(a + 1); }}")
for f in range(count, count + 8):
    print(f"__attribute__((noinline)) int f{f}(int a) {{ return a + {f}; }}")
print(f'int main() {{\n    printf("%d\\n", f{count}(3));\n    return 0;\n}}')
PY
}

branches() {
    python3 - "$1" "$2" <<'PY'
import random, sys
rng = random.Random(int(sys.argv[2]))
names = [f"v{i}" for i in range(12)]
print("extern int printf(char* fmt, ...);\nint main(int argc, char** argv) {")
for i, v in enumerate(names):
    print(f"    int {v} = argc * {i + 3};")
for _ in range(int(sys.argv[1])):
    a, b, c, d = rng.sample(names, 4)
    k = rng.randrange(1, 999)
    print(f"    if ({a} > {k}) {{\n        {b} = ({b} ^ {c}) + {k};\n    }} else {{\n        {d} = {d} & {c};\n    }}")
print('    printf("%d\\n", ' + " ^ ".join(names) + ");\n    return 0;\n}")
PY
}

checked() {
    branches "$@"
}

# cost <shape> <setting> <seeds>: the instructions to compile one program for each seed.
cost() {
    local seed total=0 count
    for seed in $(seq "$3"); do
        "$1" "$2" "$seed" >"$dir/program.c"
        perf stat -x, -o "$dir/stat" -e instructions:u \
            "$TINYC" "$dir/program.c" "${LEVEL:--O1}" -c -o "$dir/program.o" || return 1
        count=$(grep instructions "$dir/stat" | cut -d, -f1)
        total=$((total + count))
    done
    echo "$total"
}

# compare <shape> <small> <large> <seeds> <limit> <what a failure means>
compare() {
    local small large
    if ! small=$(cost "$1" "$2" "$4") || ! large=$(cost "$1" "$3" "$4"); then
        echo "scaling: a program of the shape $1 does not compile"
        return 1
    fi
    python3 - "$1" "$2" "$3" "$5" "$6" "$small" "$large" <<'PY'
import sys
shape, small, large, limit, cause, before, after = sys.argv[1:]
ratio = int(after) / int(before)
verdict = "ok" if ratio <= float(limit) else f"FAIL: {cause}, see tests/profile.sh"
print(f"scaling: {shape} {small} to {large} takes x{ratio:.2f} the instructions (limit x{limit}) {verdict}")
sys.exit(ratio > float(limit))
PY
}

status=0
compare loops 100 200 1 2.3 "something is rebuilt per loop" || status=1
compare blocks 10 1 6 7 "something is redone for each overfull point" || status=1
compare calls 300 600 1 2.3 "the call graph is walked again for each function" || status=1
compare branches 1500 3000 1 2.3 "every block is looked at for each block or edge" || status=1
LEVEL=-O0 BLITZ_VERIFY=1 compare checked 1500 3000 1 2.4 "a check goes over every value at each instruction" || status=1
TINYC="$TINYC" python3 "$ROOT/tests/explore_scaling.py" --check || status=1
exit $status
