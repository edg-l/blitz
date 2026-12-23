#!/bin/sh
# Can blitz compile a kernel?
#
# Builds tests/kernel/kernel.c at both levels and boots it in QEMU, where it takes 2000
# timer interrupts and checks that none of them changed what it was working on. Then
# leaves out one flag at a time and expects the kernel to go wrong, since a kernel that
# runs either way would show nothing.
#
#   bash tests/run_kernel.sh        (ACCEL=kvm to run on the processor itself, which
#                                    takes access to /dev/kvm)
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tests/lib.sh"
need "$TINYC" tinyc

if ! command -v qemu-system-x86_64 > /dev/null; then
    echo "skipped: qemu-system-x86_64 is not installed"
    exit 0
fi
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# boot <name> <flags...>: what the kernel printed goes to $work/<name>, and its status with
# it, where 1 is the kernel's own word that all is well.
boot() {
    name="$1"
    shift
    "$TINYC" "$ROOT/tests/kernel/kernel.c" -c "$@" -o "$work/$name.o"
    ld -nostdlib -static --no-warn-rwx-segments -z noexecstack \
        -T "$ROOT/tests/kernel/kernel.ld" "$work/$name.o" -o "$work/$name.elf"
    # One that is meant to break can hang instead of crashing.
    limit=30
    case "$name" in *-*) limit=5 ;; esac
    st=0
    # QEMU can hang while it handles the first signal, so a second one kills it.
    timeout -k 2 "$limit" qemu-system-x86_64 -accel "${ACCEL:-tcg}" -display none -serial stdio \
        -no-reboot -device isa-debug-exit,iobase=0xf4,iosize=4 \
        -kernel "$work/$name.elf" > "$work/$name" 2>&1 < /dev/null || st=$?
    echo "status $st" >> "$work/$name"
}

boot O0 -O0 -mno-red-zone -mno-sse &
boot O1 -O1 -mno-red-zone -mno-sse &
boot O0-red-zone -O0 -mno-sse &
boot O1-red-zone -O1 -mno-sse &
boot O1-sse -O1 -mno-red-zone &
wait

bad=0
for name in O0 O1 O0-red-zone O1-red-zone O1-sse; do
    want=works
    case "$name" in *-*) want=breaks ;; esac
    got=breaks
    if [ "$(tail -1 "$work/$name")" = "status 1" ]; then got=works; fi
    if [ $got != $want ]; then
        bad=$((bad + 1))
        echo "FAIL $name: $got"
        sed 's/^/    /' "$work/$name"
    fi
done
echo "kernel: 5 boots, $bad not as expected"
[ $bad = 0 ]
