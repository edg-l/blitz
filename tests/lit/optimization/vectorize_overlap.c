// Two pointers that may name one array: the loop runs a vector at a time unless the
// distance between them, checked once on entry, would let a load read what an
// earlier iteration of the same vector stores.
//
// `scale` is called with its pointers one element apart each way, in place, far
// apart, and exactly a vector apart. `mixed` moves its pointers at different speeds,
// so no one distance decides it and the bytes each reaches are compared.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # scale
// CHECK: sub
// CHECK: cmovb
// CHECK: movdqu
// CHECK-LABEL: # add
// CHECK: paddd
// CHECK-LABEL: # down
// CHECK: movdqu
// CHECK-LABEL: # mixed
// CHECK: cmovae
// CHECK: movdqu
// CHECK-LABEL: # main
// OUTPUT: 467410
// OUTPUT: 702262
// OUTPUT: 128855
// OUTPUT: 189345
// OUTPUT: 945621
// OUTPUT: 671625
// OUTPUT: 671625
// OUTPUT: 42522
// OUTPUT: 748611
// OUTPUT: 31226
// OUTPUT: 1026984
// OUTPUT: 81832
// OUTPUT: 81832
// OUTPUT: 354567
// OUTPUT: 914761
// OUTPUT: 737203
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void scale(int* d, int* s, int n) {
    for (int i = 0; i < n; i = i + 1) {
        d[i] = (s[i] * 3 + 1) & 4095;
    }
}

__attribute__((noinline)) int add(int* d, int* a, int* b, long n) {
    int total = 0;
    for (long i = 0; i < n; i = i + 1) {
        d[i] = (a[i] + b[i + 1]) & 4095;
        total = total + d[i];
    }
    return total;
}

__attribute__((noinline)) void down(int* d, int* s) {
    for (int i = 18; i >= 0; i = i - 1) {
        d[i] = s[i] ^ 5;
    }
}

__attribute__((noinline)) void mixed(int* d, int* s, int n) {
    for (int i = 0; i < n; i = i + 1) {
        d[i] = s[i * 2];
    }
}

// Every element adds one that the loop itself writes on the way, counting either way.
__attribute__((noinline)) void add_fixed_down(int* d, int* s, int* fixed, int n) {
    for (int i = n - 1; i >= 1; i = i - 1) {
        d[i] = s[i] + *fixed;
    }
}

__attribute__((noinline)) void add_fixed_up(int* d, int* s, int* fixed, int n) {
    for (int i = 1; i < n; i = i + 1) {
        d[i] = s[i] + *fixed;
    }
}

int show(int* a) {
    int h = 0;
    for (int i = 0; i < 64; i = i + 1) {
        h = (h * 31 + a[i]) & 1048575;
    }
    printf("%d\n", h);
    return 0;
}

int main(int argc, char** argv) {
    int a[64];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (i * 37 + argc) & 255;
    }
    scale(a + 1, a, 21);
    show(a);
    scale(a, a + 1, 21);
    show(a);
    scale(a, a, 21);
    show(a);
    scale(a + 4, a, 21);
    show(a);
    scale(a + 3, a, 21);
    show(a);
    scale(a + 40, a, 21);
    show(a);
    scale(a + 1, a, argc - 1);
    show(a);
    printf("%d\n", add(a + 2, a, a + 9, 20));
    show(a);
    printf("%d\n", add(a, a + 20, a + 1, 20));
    show(a);
    down(a, a + 1);
    show(a);
    down(a + 1, a);
    show(a);
    mixed(a, a + 1, 20);
    show(a);
    add_fixed_down(a, a + 32, a + 7, 30);
    show(a);
    add_fixed_up(a, a + 32, a + 14, 30);
    show(a);
    return 0;
}
