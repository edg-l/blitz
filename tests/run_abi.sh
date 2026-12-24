#!/usr/bin/env bash
# Do blitz and cc agree on the calling conventions?
#
#   bash tests/run_abi.sh [stem...]
#
# Compiles the caller and the callee of every program gen_abi.py enumerates, SysV and
# `ms_abi`, one with cc and the other with tinyc, both ways round and at both levels,
# and runs them. Then the pairs in tests/abi/, some of whose callees only cc can compile. A
# program compiled by one compiler agrees with itself whatever it does, which is all the
# `abi` shape of run_fuzz.sh can see. tests/abi/probe.S is linked in between the two
# halves, and checks each register that has to survive and overwrites each that need not.
#
# A failure prints the program, which side tinyc compiled, and what it printed:
# gen_abi.py says what each number means, and probe.S from 900 on.
#
# Env: JOBS, TINYC, CC.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"
need "$TINYC" tinyc

# check <work dir> <name> <object...>: links the objects, runs them, reports.
check() {
    local dir=$1 name=$2 got status
    shift 2
    if ! "$CC" -o "$dir/$name" "$@" "$dir/probe.o" -Wl,--wrap=callee,--wrap=printf 2>"$dir/$name.err"; then
        echo "FAIL $name: $(head -1 "$dir/$name.err")"
        return
    fi
    got=$(limited 10 "$dir/$name")
    status=$?
    if [ "$status" -eq 0 ] && [ "$got" = "$expected" ]; then
        echo "ok $name"
    else
        echo "FAIL $name: exit $status, printed '$(echo "$got" | tr '\n' ' ')'"
    fi
}

if [ "${1:-}" = --one ]; then
    main=$2
    stem=${main%.main.c}
    name=$(basename "$stem")
    dir=$(mktemp -d)
    trap 'rm -rf "$dir"' EXIT
    expected=$(sed -n 's,^// OUTPUT: ,,p' "$main")
    export CC TINYC
    convention=$(grep -q ms_abi "$main" && echo -DMS_ABI)
    structs=$(grep -q probe_lost "$main" && echo -DSTRUCTS)
    "$CC" $convention $structs -c "$ROOT/tests/abi/probe.S" -o "$dir/probe.o" || echo "FAIL $name: probe"
    for half in main callee; do
        "$CC" -O2 -w -fno-builtin -c "$stem.$half.c" -o "$dir/$half.cc.o" || echo "FAIL $name: cc"
    done
    for level in 0 1; do
        for half in main callee; do
            grep -q ms_va_start "$stem.$half.c" && continue
            other=$([ "$half" = main ] && echo callee || echo main)
            if ! "$TINYC" "$stem.$half.c" "-O$level" -c -o "$dir/$half.o" 2>"$dir/err"; then
                echo "FAIL $name, $half at -O$level: $(tail -1 "$dir/err")"
                continue
            fi
            check "$dir" "$name.$half-by-blitz-O$level" "$dir/$half.o" "$dir/$other.cc.o"
        done
    done
    exit
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/programs"
python3 "$ROOT/tests/fuzz/gen_abi.py" --split --out-dir "$work/programs" >"$work/stems" || exit 1
if [ $# -gt 0 ]; then
    printf '%s\n' "$@" >"$work/stems"
fi
sed "s,.*,$work/programs/&.main.c," "$work/stems" >"$work/files"
[ $# -gt 0 ] || ls "$ROOT"/tests/abi/*.main.c >>"$work/files"
export CC TINYC
xargs -a "$work/files" -d '\n' -P "$JOBS" -n1 bash "$0" --one >"$work/out"
grep '^FAIL' "$work/out" | sort
passed=$(grep -c '^ok' "$work/out")
failed=$(grep -c '^FAIL' "$work/out")
echo "abi: $(wc -l <"$work/files") programs, $passed calls between compilers right, $failed wrong"
[ "$failed" -eq 0 ] && [ "$passed" -gt 0 ]
