// The position of the largest is kept in lanes beside it.
//
// Among equal values the first in the loop's order wins, which is the lowest index in
// `first_largest` and the highest in `last_smallest`. The arrays hold few different values,
// so there are always equal ones, in one lane and across lanes. `last_largest` takes an equal
// value too and stays scalar.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # first_largest
// CHECK: pcmpgtd
// CHECK: pcmpeqd
// CHECK: cmovg
// CHECK-LABEL: # last_smallest
// CHECK: pcmpgtd
// CHECK: pcmpeqd
// CHECK: cmovl
// CHECK-LABEL: # last_largest
// CHECK-NOT: pcmpgtd
// CHECK-LABEL: # main

extern int printf(char* fmt, ...);

__attribute__((noinline)) int first_largest(int* v, int n) {
    int best = v[0];
    int at = 0;
    for (int i = 1; i < n; i = i + 1) {
        if (v[i] > best) {
            best = v[i];
            at = i;
        }
    }
    return at;
}
__attribute__((noinline)) int last_smallest(int* v, int n) {
    int best = 1000;
    int at = -1;
    for (int i = n - 1; i >= 0; i = i - 1) {
        if (best > v[i]) {
            at = i;
            best = v[i];
        }
    }
    return at;
}
__attribute__((noinline)) int last_largest(int* v, int n) {
    int best = v[0];
    int at = 0;
    for (int i = 1; i < n; i = i + 1) {
        if (v[i] >= best) {
            best = v[i];
            at = i;
        }
    }
    return at;
}
int main(int argc, char** argv) {
    int v[70];
    unsigned int check = 0;
    for (int kinds = 1; kinds < 9; kinds = kinds + 1) {
        int x = argc;
        for (int i = 0; i < 70; i = i + 1) {
            x = (x * 1103 + 12345) & 1048575;
            v[i] = (x >> 7) % kinds - 3;
        }
        for (int n = 1; n < 71; n = n + 1) {
            check = check * 31 + (unsigned int)first_largest(v, n);
            check = check * 31 + (unsigned int)last_smallest(v, n);
            check = check * 31 + (unsigned int)last_largest(v, n);
        }
    }
    printf("%u\n", check);
    return 0;
}
