// A mask is dropped when the value under it cannot reach the bits it clears.
//
// `(i & 255) * 3 + (s & 63)` is at most 828. Known bits alone round 765 up to
// ten bits and lose it at the addition, so `drops` needs the bound itself. The
// rest must keep their mask or their sign: a counter read after its loop holds
// the bound and not one less, a step can carry it past the bound, an entry
// value can exceed it when the body never runs, a sum or product can wrap, and
// a negative value has no small unsigned range.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # drops
// CHECK-NOT: 0x3ff
// CHECK-LABEL: # after
// CHECK: 0x3f
// CHECK-LABEL: # overshoots
// OUTPUT: 828 63
// OUTPUT: 0
// OUTPUT: 2
// OUTPUT: 4
// OUTPUT: 268431360 1
// OUTPUT: -3 -1 505
// OUTPUT: 70 12
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int drops(int i, int s) {
    return ((i & 255) * 3 + (s & 63)) & 1023;
}

__attribute__((noinline)) int after(int* a) {
    int i = 0;
    for (i = 0; i < 64; i = i + 1) {
        a[i & 63] = i;
    }
    return i & 63;
}

__attribute__((noinline)) int overshoots(int* a) {
    int i = 0;
    for (i = 0; i < 64; i = i + 3) {
        a[i & 63] = i;
    }
    return i & 63;
}

__attribute__((noinline)) int never_runs(int* a) {
    int i = 68;
    while (i < 60) {
        a[i & 63] = i;
        i = i + 1;
    }
    return i & 63;
}

__attribute__((noinline)) unsigned int wraps(unsigned int x) {
    return ((x & 1048575) * 4096) & 268435455;
}

__attribute__((noinline)) unsigned int sum_wraps(unsigned int x) {
    return ((x | 4294967294) + (x & 1) + 1) & 65535;
}

__attribute__((noinline)) int negative(int x) {
    int r = x % 4;
    int q = x / 4;
    printf("%d %d %d\n", r, q, (x - 0) & 511 & (x | 509));
    return r;
}

__attribute__((noinline)) int descending(int* a) {
    int s = 0;
    for (int i = 11; i >= 0; i = i - 1) {
        s = s + ((i - 1) & 15);
    }
    return s;
}

int main(int argc, char** argv) {
    int a[64];
    printf("%d %d\n", drops(argc * 255, argc * 63), drops(0, argc * 63));
    printf("%d\n", after(a));
    printf("%d\n", overshoots(a));
    printf("%d\n", never_runs(a));
    printf("%u %u\n", wraps(argc * 1048575), sum_wraps(argc));
    negative(argc * -7);
    printf("%d %d\n", descending(a), a[12]);
    return 0;
}
