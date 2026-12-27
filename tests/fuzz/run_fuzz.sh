#!/bin/sh
# Generate UB-free C programs and check blitz against three oracles.
#
# The oracles themselves live in oracles.sh, shared with run_corpus.sh. This
# script is the generator driver: it decides which programs get checked.
#
# Every generated program is free of undefined behavior by construction (see
# gen_c.py), so any disagreement is a compiler bug rather than a program that
# was entitled to two answers.
#
# Usage:
#   bash tests/fuzz/run_fuzz.sh [count] [shape]
#
#   count   number of programs per shape (default 400)
#   shape   mixed | args | pressure | state | index | mask | tail | sum | cond | pick | float | bits | divide | guard | chain | jump | fields | pun | carried | exact | abi | all  (default all)
#
# `abi` is the odd one out and deliberately so: it is an enumeration, not a
# sample, so it ignores `count` and emits the same programs every run (see
# gen_abi.py). It lives here rather than in a gate of its own because the oracles
# and the driver are the same ones -- `bash tests/fuzz/run_fuzz.sh 0 abi` is the
# way to run just it.
#
# THE WIDTH IS THE POINT. A narrow sweep is not a cheaper version of this check,
# it is a different and much weaker one: at 30 seeds a shape all three shapes
# were green while seven programs miscompiled, and the -O1 allocator bug in
# corpus/fixed/args-seed310.c is at seed 310 and appears in one shape only.
#
# One program per job, `JOBS` jobs at a time (default: every core), each in a
# directory of its own. Failures are printed after the progress dots, in seed
# order whatever order the jobs finished in. `JOBS=1` is the sequential run, for
# when a failure might be the parallelism itself.
#
# `state` comes from gen_state.py: loops driven by a variable that only holds a
# few constants, which `compile::specialize` copies and gen_c.py seldom builds.
#
# `index` comes from gen_index.py: array loops whose subscripts run with and
# against the counter, at strides, counting up and down, over local arrays that
# are then handed on in tail position. The vectorizer, strength reduction and
# the tail calls all consume that shape.
#
# `mask` comes from gen_mask.py: several running totals a loop, masked as they
# step, read whole and in part inside the loop and after it. `compile::mask_sink`
# decides from the readers whether a mask may move.
#
# `tail` comes from gen_tail.py: functions that call themselves or each other in tail position,
# which `compile::tail_loop` and `compile::tail_cycle` turn into loops, and near misses that must stay calls.
#
# `sum` comes from gen_sum.py: loops that only count and sum, up to the ends of the
# counter's type, which `compile::closed_form` replaces by their result.
#
# `cond` comes from gen_cond.py: loops whose totals and stored values depend on `if`s,
# which `vectorize::flatten` turns into masks, with stores in the arms, which
# `compile::store_join` moves to the join.
#
# `pick` comes from gen_pick.py: walks over linked structs whose `if`s choose which field
# to read, which `compile::ifconv` turns into two loads and a `Select`.
#
# `float` comes from gen_float.py: loops over arrays of floats, compared to the last bit,
# which `compile::vectorize` computes in lanes.
#
# `bits` comes from gen_bits.py: loops that shift and xor a value a bit at a time, as a CRC
# does, which `compile::xor_tables` reads from tables.
#
# `divide` comes from gen_divide.py: divisions and remainders by constants, around the values
# where `egraph::divide` would be off by one.
#
# `guard` comes from gen_guard.py: divisions by variables behind a branch, a loop that may not
# run or a call that exits, shared between branches.
#
# `chain` comes from gen_chain.py: totals that are sums of several terms, nested, subtracted
# and mixed with other operations, which `compile::reassociate` puts in another order.
#
# `jump` comes from gen_jump.py: `switch`, `goto` and initializers, whose blocks are entered
# from several places and do not nest.
#
# `pun` comes from gen_pun.py: unions of floats and integers, written through one member and
# read through another.
#
# `fields` comes from gen_fields.py: structs with bit-fields, whose reads and writes share
# bytes. It has no predicted answer, so only cc and the other level judge it.
#
# `carried` comes from gen_carried.py: loops that carry more values than there are registers
# and read them after it, which `compile::slot_args` stores on the way back alone.
#
# `exact` comes from gen_exact.py: integers of 128 bits, the overflow and bit built-ins,
# arrays as long as a value says and `goto` to an address from a table.
#
# The table at the end counts the programs of each shape whose -O1 compile used
# each transform (`trace::TRANSFORMS`). A full sweep in which one is never used
# fails: passing says nothing about a pass no program reached. The cure is a
# generator that makes the shape the pass consumes. The ones in NEEDS_CPU are only for
# newer processors, so a sweep as a plain x86-64 one does not ask for them. MUST_USE="a b"
# fails any sweep in which one of those is never used.
#
# Failing programs are left in the work directory and the path is printed. Save
# one into tests/fuzz/corpus/ to make it part of the seconds-long regression
# check.
#
# The seeds are 1 to `count`, the same every run, so that a gate's answer depends on
# the compiler alone. `FIRST=<seed>` starts elsewhere, which is how `tests/hunt.sh`
# covers programs no run has seen.
#
# `VARY=1` also varies the programs' mix and the compiler's own choices by the seed; see
# `vary` in tests/lib.sh. A failure then names the `BLITZ_STRESS` it needs.
#
# Honors BLITZ_VERIFY, CC, and COMPILE_TIMEOUT (seconds per compile before it is
# reported as a hang; default 60).
#
# Set RESULTS=<path> to also write one machine-readable line per program and
# level:
#
#   <shape>-<seed> <level> pass
#   <shape>-<seed> <level> fail <kind>
#
# The shape is part of the key because one sweep covers every seeded shape and seed
# 1 is a different program in each.
#
# with kind one of no-compile, hang, exit-nonzero, wrong-predicted, wrong-cc, or
# levels-disagree (recorded against level `both`). compare_ref.sh joins two of
# these files to say which pairs a change moved, since judging a change per seed
# hides one level going backwards while the other improves.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

. "$ROOT/tests/lib.sh"
need "$TINYC" tinyc
COUNT="${1:-400}"
SHAPE="${2:-all}"
FIRST="${FIRST:-1}"
# Seconds any single compile may take before it counts as a hang.
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-60}"

. "$SCRIPT_DIR/oracles.sh"

# One job: `--one <dir> <shape> <seed or abi stem>`. Leaves what it printed in
# <dir>/out, its verdict (pass, fail or skip) in <dir>/verdict and its RESULTS
# lines in <dir>/results.
if [ "$1" = --one ]; then
    WORK="$2"
    shape="$3"
    seed="$4"
    mkdir -p "$WORK"
    if [ -n "$RESULTS" ]; then
        RESULTS="$WORK/results"
    fi
    if [ "$shape" = abi ]; then
        src="$WORK/../abi/$seed.c"
        key="$seed"
        label="$seed"
    else
        src="$WORK/p$shape$seed.c"
        key="$shape-$seed"
        label="$shape seed $seed"
        if [ -n "$VARY" ]; then
            vary "$seed"
            label="$label${BLITZ_STRESS:+ BLITZ_STRESS=$BLITZ_STRESS}"
        fi
        if ! generate_program "$shape" "$seed" "$src"; then
            echo skip > "$WORK/verdict"
            exit 0
        fi
    fi
    FIRED="$WORK/fired"
    st=0
    check_program "$key" "$label" "$src" > "$WORK/out" || st=$?
    case "$st" in
        0) echo pass > "$WORK/verdict"; printf "." ;;
        2) echo skip > "$WORK/verdict"; printf "s" ;;
        *) echo fail > "$WORK/verdict"; printf "F" ;;
    esac
    exit 0
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/blitz_fuzz_XXXXXX")"

if [ -n "$RESULTS" ]; then
    : > "$RESULTS"
fi

if [ "$SHAPE" = all ]; then
    SHAPES="abi mixed args pressure state index mask tail sum cond pick float bits divide guard chain jump fields pun carried exact"
else
    SHAPES="$SHAPE"
fi

# The programs of one shape, in the order they are reported.
#
# `abi` is enumerated: a fixed set, so the count says nothing about it. First in
# the sweep because it covers the calling convention every other shape depends
# on -- a broken ABI makes the random programs fail in ways that read as
# anything but.
programs() {
    if [ "$1" = abi ]; then
        mkdir -p "$WORK/abi"
        python3 "$SCRIPT_DIR/gen_abi.py" --out-dir "$WORK/abi"
    else
        seq "$FIRST" "$((FIRST + COUNT - 1))"
    fi
}

export TINYC CC COMPILE_TIMEOUT RESULTS VARY
total_fail=0

for shape in $SHAPES; do
    pass=0
    fail=0
    skip=0
    programs "$shape" | tr -s ' ' '\n' > "$WORK/$shape.list"
    sed "s|.*|$WORK/$shape-& $shape &|" "$WORK/$shape.list" \
        | xargs -P "$JOBS" -L 1 sh "$SCRIPT_DIR/run_fuzz.sh" --one
    printf "\n"

    while read -r seed; do
        dir="$WORK/$shape-$seed"
        # A job that died left no verdict, and that is a failure of the check.
        case "$(cat "$dir/verdict" 2>/dev/null)" in
            pass) pass=$((pass + 1)) ;;
            skip) skip=$((skip + 1)) ;;
            fail) fail=$((fail + 1)) ;;
            *) fail=$((fail + 1)); printf "\nFAIL %s %s: the check itself died\n" "$shape" "$seed" ;;
        esac
        if [ -s "$dir/out" ]; then
            cat "$dir/out"
        fi
        if [ -n "$RESULTS" ] && [ -f "$dir/results" ]; then
            cat "$dir/results" >> "$RESULTS"
        fi
    done < "$WORK/$shape.list"

    if [ "$shape" = abi ]; then
        printf "\n%d programs (abi, enumerated): %d passed, %d failed, %d skipped\n" \
            "$((pass + fail + skip))" "$pass" "$fail" "$skip"
    else
        printf "\n%s programs (%s): %d passed, %d failed, %d ungeneratable\n" \
            "$COUNT" "$shape" "$pass" "$fail" "$skip"
    fi
    if [ "$skip" -gt 0 ] && [ "$((pass + fail))" -eq 0 ]; then
        printf "FAIL %s: no program was generated, so nothing was checked\n" "$shape"
        fail=1
    fi
    total_fail=$((total_fail + fail))
done

# How many programs of each shape made the compiler use each transform. A
# transform with a zero in every column is one this sweep says nothing about.
fired_table() {
    for shape in $SHAPES; do
        printf 'shape %s\n' "$shape"
        while read -r seed; do
            printf 'program\n'
            cat "$WORK/$shape-$seed/fired" 2>/dev/null || true
        done < "$WORK/$shape.list"
    done | awk '
        $1 == "shape" { shapes[++ns] = $2; next }
        $1 == "program" { program++; next }
        {
            for (i = 1; i <= NF; i++) {
                if (split($i, kv, "=") != 2 || kv[1] == "name") continue
                if (!(kv[1] in known)) { known[kv[1]] = 1; order[++n] = kv[1] }
                if (kv[2] > 0 && !((program, kv[1]) in seen)) {
                    seen[program, kv[1]] = 1
                    hits[shapes[ns], kv[1]]++
                    total[kv[1]]++
                }
            }
        }
        END {
            printf "%-22s", "programs using"
            for (s = 1; s <= ns; s++) printf " %8s", shapes[s]
            printf "\n"
            for (i = 1; i <= n; i++) {
                printf "%-22s", order[i]
                for (s = 1; s <= ns; s++) printf " %8d", hits[shapes[s], order[i]]
                printf "\n"
                if (!total[order[i]]) never = never " " order[i]
            }
            if (never != "") printf "never used:%s\n", never
        }
    '
}
fired_table > "$WORK/fired.txt"
cat "$WORK/fired.txt"
# At the default width every transform is reached, so one that is not means a
# generator stopped making the shape or a pass stopped seeing it.
NEEDS_CPU="vec-ymm vec-outer-ymm"
never=" $(sed -n 's/^never used: *//p' "$WORK/fired.txt") "
missing=""
if [ "$SHAPE" = all ] && [ "$COUNT" -ge 400 ]; then
    for name in $never; do
        case " $NEEDS_CPU " in *" $name "*) ;; *) missing="$missing $name" ;; esac
    done
fi
for name in ${MUST_USE:-}; do
    case "$never" in *" $name "*) missing="$missing $name" ;; esac
done
if [ -n "$missing" ]; then
    echo "FAIL: this sweep does not test$missing"
    total_fail=$((total_fail + 1))
fi

if [ "$total_fail" -eq 0 ]; then
    rm -rf "$WORK"
else
    echo "failing programs kept in $WORK"
fi
[ "$total_fail" -eq 0 ]
