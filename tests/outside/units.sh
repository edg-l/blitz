# Shared by run_outside.sh and run_outside_perf.sh. Sourced by bash, after tests/lib.sh and
# with OUTSIDE set.

# outside_units <driver> <work dir>: preprocesses a program of tests/outside, and the files its
# `// WITH:` lines name, into the work dir, and sets `units` to their paths without a suffix.
# What a compiler of this system says goes to <work dir>/said.
outside_units() {
    local here="$ROOT/tests/outside" sources=("$1") flags=() source flag unit
    for source in $(sed -n 's|^// WITH: ||p' "$1"); do
        case "$source" in
            parts/*) sources+=("$here/$source") ;;
            *) sources+=("$OUTSIDE/$source") ;;
        esac
    done
    for flag in $(sed -n 's|^// FLAGS: ||p' "$1"); do
        flags+=("${flag//\$OUTSIDE/$OUTSIDE}")
    done
    units=()
    for source in "${sources[@]}"; do
        # Two of them can have one name in different folders.
        unit="${source#"$OUTSIDE/"}"
        unit="${unit#"$here/"}"
        unit="$2/$(echo "${unit%.c}" | tr / _)"
        units+=("$unit")
        "$CC" -E -P -nostdinc "-DOUTSIDE=\"$OUTSIDE\"" "${flags[@]}" \
            -I "$here/include" -I "$here" -I "$OUTSIDE" "$source" \
            >"$unit.c" 2>"$2/said" || return 1
    done
}
