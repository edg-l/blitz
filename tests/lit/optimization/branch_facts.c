// What a branch proves about a sign, and what a loop passes on its way out.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 1 2 10 1
// OUTPUT: 100 77
// OUTPUT: 100 77
// OUTPUT: 100 -12
// OUTPUT: 0 0
// OUTPUT: 1 12
// OUTPUT: 2 77
// OUTPUT: 1 77
// OUTPUT: -1 -15 77
// OUTPUT: 0 5 -1 -1
// EXIT: 0

extern int printf(char* fmt, ...);

// Above nine the quotient is unsigned: one multiply and one shift, no sign fix.
// CHECK-LABEL: # digits
// CHECK-NOT: sar
// CHECK-NOT: idiv
// CHECK: ret
__attribute__((noinline)) int digits(int v) {
    int n = 1;
    while (v > 9) {
        v = v / 10;
        n = n + 1;
    }
    return n;
}

// The end is negative, so the branch proves nothing about the sign.
// CHECK-LABEL: # near_zero
// CHECK: ret
__attribute__((noinline)) int near_zero(int v) {
    if (v >= 0 - 1) {
        return v / 10 + v % 3;
    }
    return 100;
}

// Two compares against constants, one of them negative, are one unsigned compare.
// CHECK-LABEL: # in_window
// CHECK: cmp {{ *}}{{[a-z0-9]+}},0x9
// CHECK-NEXT: jbe
// CHECK: ret
__attribute__((noinline)) int in_window(int v) {
    if (v >= 0 - 5 && v < 5) {
        return v * 3;
    }
    return 77;
}

// The -1 of a search that finds nothing is not loaded in the loop.
// CHECK-LABEL: # find
// CHECK-NOT: 0xffffffff
// CHECK: jl
// CHECK: 0xffffffff
// CHECK: ret
__attribute__((noinline)) int find(int* a, int n, int want) {
    int at = 0 - 1;
    for (int i = 0; i < n; i = i + 1) {
        if (a[i] == want) {
            at = i;
            break;
        }
    }
    return at;
}

int main(void) {
    int a[6];
    for (int i = 0; i < 6; i = i + 1) {
        a[i] = i * i - 4;
    }
    printf("%d %d %d %d\n", digits(7), digits(10), digits(2147483647), digits(0 - 50));
    for (int v = 0 - 12; v < 13; v = v + 4) {
        printf("%d %d\n", near_zero(v), in_window(v));
    }
    printf("%d %d %d\n", near_zero(0 - 1), in_window(0 - 5), in_window(5));
    printf("%d %d %d %d\n", find(a, 6, 0 - 4), find(a, 6, 21), find(a, 6, 3), find(a, 0, 5));
    return 0;
}
