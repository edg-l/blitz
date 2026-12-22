// Loops with an unsigned or a `!=` test, which is how a `size_t` length is usually
// counted. The vector loop compares in the scalar test's own order, and one that stops
// on its limit alone runs the whole vectors in its trip count.
//
// `widened` indexes with a 32-bit unsigned counter plus one, which cannot wrap below
// `n`; `wraps` adds more than the test leaves room for, and stays scalar. `lowest`
// starts at the least `int`, where a bound clamped to that value must still run nothing.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # size
// CHECK: movdqu
// CHECK-LABEL: # widened
// CHECK: movdqu
// CHECK-LABEL: # wraps
// CHECK-NOT: movdqu
// CHECK-LABEL: # until
// CHECK: movdqu
// CHECK-LABEL: # backwards
// CHECK: movdqu
// CHECK-LABEL: # through
// CHECK: paddd
// CHECK-LABEL: # lowest
// OUTPUT: 507936
// OUTPUT: 1
// OUTPUT: 843846
// OUTPUT: 39
// OUTPUT: 578392
// OUTPUT: 114
// OUTPUT: 953474
// OUTPUT: 226
// OUTPUT: 334840
// OUTPUT: 375
// OUTPUT: 761166
// OUTPUT: 561
// OUTPUT: 907328
// OUTPUT: 784
// OUTPUT: 139930
// OUTPUT: 788
// OUTPUT: 984608
// OUTPUT: 829
// OUTPUT: 752982
// OUTPUT: 907
// OUTPUT: 814936
// OUTPUT: 1022
// OUTPUT: 623538
// OUTPUT: 1174
// OUTPUT: 1
// OUTPUT: 3
// OUTPUT: 6
// OUTPUT: 10
// OUTPUT: 15
// OUTPUT: 21
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void size(int* d, int* s, unsigned long n) {
    for (unsigned long i = 0; i < n; i = i + 1) {
        d[i] = s[i] * 3;
    }
}

__attribute__((noinline)) void widened(int* d, int* s, unsigned int n) {
    for (unsigned int i = 0; i < n; i = i + 1) {
        d[i] = s[i + 1] + 1;
    }
}

__attribute__((noinline)) void wraps(int* d, int* s, unsigned int n) {
    for (unsigned int i = 0; i < n; i = i + 1) {
        d[i] = s[i + 2] + 1;
    }
}

__attribute__((noinline)) void until(int* d, int* s, int n) {
    for (int i = 0; i != n; i = i + 1) {
        d[i] = s[i] ^ 21;
    }
}

__attribute__((noinline)) void backwards(int* d, int* s, unsigned long n) {
    for (unsigned long i = n; i != 0; i = i - 1) {
        d[i - 1] = s[i - 1] + 7;
    }
}

__attribute__((noinline)) int through(int* s, unsigned int last) {
    int t = 0;
    for (unsigned int i = 0; i <= last; i = i + 1) {
        t = t + s[i];
    }
    return t;
}

__attribute__((noinline)) int lowest(int from, int last) {
    int t = 0;
    for (int i = from; i <= last; i = i + 1) {
        t = t + (i & 7) + 1;
    }
    return t;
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
    int b[64];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (i * 37 + argc) & 255;
        b[i] = i;
    }
    for (int n = 0; n < 12; n = n + 1) {
        size(b, a, (unsigned long)n);
        widened(b + 12, a, (unsigned int)n);
        wraps(b + 24, a, (unsigned int)n);
        until(b + 36, a, n);
        backwards(b + 48, a, (unsigned long)n);
        show(b);
        printf("%d\n", through(a, (unsigned int)n));
    }
    int least = (0 - 2147483647) - 1;
    for (int k = 0; k < 6; k = k + 1) {
        printf("%d\n", lowest(least, least + k));
    }
    return 0;
}
