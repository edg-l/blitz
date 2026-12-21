// A running total masked every iteration, masked where it is read instead.
//
// `total` is the shape: no `and` between the loop's label and its branch, one
// after it. The rest are where leaving the mask off could show: a total that
// starts above its mask and is read whole, one read whole inside the loop, a
// step under a condition, one total through two loops and a `break`, totals
// that step from each other's low bits, and a mask that is not of low bits.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # total
// CHECK: imul
// CHECK-NOT: 0x3ff
// CHECK: jl
// CHECK: and    {{[a-z0-9]+}},0x3ff
// CHECK-LABEL: # starts_high
// OUTPUT: 630
// OUTPUT: 5000 223
// OUTPUT: 46818
// OUTPUT: 141
// OUTPUT: 142 28
// OUTPUT: 75 3
// OUTPUT: 3072
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int total(int n, int k) {
    int t = 0;
    for (int i = 0; i < n; i = i + 1) {
        t = (t * k + i) & 1023;
    }
    return t;
}

__attribute__((noinline)) int starts_high(int n, int start) {
    int t = start;
    for (int i = 0; i < n; i = i + 1) {
        t = (t + i) & 511;
    }
    return t;
}

__attribute__((noinline)) int read_inside(int n) {
    int t = 0;
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        t = (t + i * 5) & 1023;
        s = s + t;
    }
    return s;
}

__attribute__((noinline)) int conditional(int n) {
    int t = 0;
    for (int i = 0; i < n; i = i + 1) {
        if ((i & 3) != 1) {
            t = (t + i) & 255;
        }
    }
    return t;
}

__attribute__((noinline)) void two_loops(int n, int stop) {
    int t = 0;
    int found = 0;
    for (int i = 0; i < n; i = i + 1) {
        for (int j = 0; j < n; j = j + 1) {
            t = (t + 3) & 255;
            if (i * j == stop) {
                found = (found + j) & 63;
                break;
            }
        }
    }
    printf("%d %d\n", t, found);
}

__attribute__((noinline)) void low_bits(int n) {
    int a = 1;
    int b = 2;
    for (int i = 0; i < n; i = i + 1) {
        a = (a + (b & 7)) & 127;
        b = (b * 3 + (a & 15)) & 127;
    }
    printf("%d %d\n", a, b);
}

__attribute__((noinline)) int middle_bits(int n) {
    int t = 0;
    for (int i = 0; i < n; i = i + 1) {
        t = (t + 777) & 4080;
    }
    return t;
}

int main(int argc, char** argv) {
    int n = 99 + argc;
    printf("%d\n", total(n, 5));
    printf("%d %d\n", starts_high(argc - 1, 5000), starts_high(n, 5000 & 4095 | 1));
    printf("%d\n", read_inside(n));
    printf("%d\n", conditional(n));
    two_loops(n, 12);
    low_bits(n);
    printf("%d\n", middle_bits(n));
    return 0;
}
