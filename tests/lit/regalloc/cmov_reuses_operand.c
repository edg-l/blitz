// A `cmov` overwrites one of its two values, so where that value dies the
// result takes its register and no `mov` is needed: the false value as written,
// or the true one with the condition negated. In `keep_false` the subtraction
// also sets the flags the select reads, and naming those flags must not keep
// its register busy.

// RUN: %tinyc %s --emit-asm 2>&1
// EXIT: 0
// OUTPUT: 5 13
// OUTPUT: 30 100 25 45

extern int printf(char* fmt, ...);

// CHECK-LABEL: # keep_false
// CHECK-NOT: mov    e
// CHECK: cmovg
// CHECK-NOT: mov    e
// CHECK: ret
__attribute__((noinline))
int keep_false(int a, int b, int c) {
    int t = (a * 3 + b) & 1023;
    if (t > c) {
        t = t - c;
    } else {
        t = t + c;
    }
    return t & 511;
}

// Only the true value dies: the product reads the false one after the select.
// CHECK-LABEL: # keep_true
// CHECK-NOT: mov    e
// CHECK: cmovle
__attribute__((noinline))
int keep_true(int a, int b, int c) {
    int t = a * 3;
    int f = b * 5;
    int r = f;
    if (c > 4) { r = t; }
    return r * f;
}

// CHECK-LABEL: # main
int main(int argc, char** argv) {
    int k = argc - argc;
    printf("%d %d\n", keep_false(3, 1, 5), keep_false(1, 1, 9 + k));
    printf("%d %d %d %d\n", keep_true(1 + k, 2, 5), keep_true(1, 2 + k, 3),
           keep_true(4, 1, 2 + k), keep_true(3 + k, 1, 5));
    return 0;
}
