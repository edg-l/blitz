// The round in which a choice by the counter comes out differently runs apart. The loop is left with
// neither the comparison nor the conditional move, and hands `o[i + 1]` on in a register.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// CHECK-LABEL: # carry
// CHECK-NOT: cmov
// CHECK-NOT: imul
// CHECK: j{{l|b|ne}}
// CHECK: imul {{.*}},0x25
// CHECK: ret
//
// CHECK-LABEL: # first
// CHECK-NOT: cmov
// CHECK: ret
//
// OUTPUT: 28364 20233 180783558551810784 36484 35619 3341599
// EXIT: 0
extern int printf(const char *f, ...);

__attribute__((noinline)) void carry(long *o) {
    for (int i = 0; i < 16; ++i) {
        o[i] += 1L << 16;
        long c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= c << 16;
    }
}

__attribute__((noinline)) long first(const long *a, long *b) {
    long s = 0;
    for (int i = 0; i < 40; ++i) {
        long before = a[i == 0 ? 39 : i - 1];
        s = (s * 3 + before) & 65535;
        b[i] = s ^ before;
    }
    return s;
}

// Both ends differ: one is taken apart, the other stays a choice.
__attribute__((noinline)) long both(const long *a) {
    long s = 0;
    int i;
    for (i = 30; i >= 0; i--) {
        s = (s * 5 + a[i == 30 ? 0 : i + 1] - a[i == 0 ? 30 : i - 1]) & 65535;
        if (s == 77777) break;
    }
    return s * 100 + i;
}

int main(void) {
    long o[16], a[40], b[40];
    for (int i = 0; i < 16; i++) o[i] = i * 99991 - 300000;
    carry(o);
    long s = 0;
    for (int i = 0; i < 16; i++) s = s * 7 + o[i];
    for (int i = 0; i < 40; i++) a[i] = i * i + 3;
    long f = first(a, b);
    printf("%ld %ld %ld %ld %ld %ld\n", o[0], o[15], s, f, b[0] + b[39], both(a));
    return 0;
}
