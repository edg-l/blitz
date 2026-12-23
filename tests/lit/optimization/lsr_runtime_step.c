// An address that advances by a value the loop does not change, carried as a pointer:
// `b[k * n + j]` steps by `n * 4`.
//
// `column` is the shape the asm checks read. The rest are where the pointer and the
// multiply could part company: a counter that steps down by two, a 64-bit index, two
// addresses a constant apart, a diagonal whose step is `n + 1`, a negative step, a loop
// left early, a loop that never runs, a product read as a value, and an access only
// some rounds make while `k * n` wraps back into the array in between.

// PASSES: -vectorize
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # column
// CHECK-NOT: imul
// CHECK: lea    {{([a-z0-9]+),\[[a-z0-9]+\+[a-z0-9]+\*4\]}}
// CHECK-NOT: imul
// CHECK-LABEL: # down
// OUTPUT: 264
// OUTPUT: 0
// OUTPUT: 56
// OUTPUT: 264
// OUTPUT: 2560
// OUTPUT: 55334
// OUTPUT: 8800
// OUTPUT: 80
// OUTPUT: 208
// OUTPUT: 12
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int column(int* b, int n, int j) {
    int s = 0;
    for (int k = 0; k < n; k = k + 1) {
        s = (s ^ b[k * n + j]) + k;
    }
    return s;
}

__attribute__((noinline)) int down(int* b, int n, int j) {
    int s = 0;
    for (int k = n - 1; k >= 0; k = k - 2) {
        s = (s ^ b[k * n + j]) + k;
    }
    return s;
}

__attribute__((noinline)) long wide(int* b, long n, long j) {
    long s = 0;
    for (long k = 0; k < n; k = k + 1) {
        s = (s ^ b[k * n + j]) + k;
    }
    return s;
}

__attribute__((noinline)) int pair(int* b, int n) {
    int s = 0;
    for (int k = 0; k < n; k = k + 1) {
        s = (s ^ b[k * n + 1]) + b[k * n + 3];
        b[k * n + 2] = s & 255;
    }
    return s;
}

__attribute__((noinline)) int diagonal(int* b, int n) {
    int s = 0;
    for (int k = 0; k < n; k = k + 1) {
        s = s * 3 + b[k * n + k] & 65535;
    }
    return s;
}

__attribute__((noinline)) int backwards(int* b, int step, int from) {
    int s = 0;
    for (int k = 0; k < 8; k = k + 1) {
        s = s * 3 + b[from + k * step] & 65535;
    }
    return s;
}

__attribute__((noinline)) int leaves(int* b, int n, int stop) {
    int k = 0;
    while (k < n) {
        if (b[k * n + 5] == stop) {
            break;
        }
        k = k + 1;
    }
    return k * n;
}

__attribute__((noinline)) int product(int n, int m) {
    int s = 0;
    for (int k = 0; k < n; k = k + 1) {
        s = (s ^ (k * m)) + 3;
    }
    return s;
}

__attribute__((noinline)) int wraps(int* b, unsigned int n) {
    int s = 0;
    for (unsigned int k = 0; k < 16; k = k + 1) {
        if ((k & 3) == 0) {
            s = s + b[(int)(k * n) + 7];
        }
    }
    return s;
}

int main(int argc, char** argv) {
    int b[1024];
    for (int i = 0; i < 1024; i = i + 1) {
        b[i] = i * 37 & 255;
    }
    int n = 15 + argc;
    unsigned int quarter = 1073741823;
    printf("%d\n", column(b, n, 3));
    printf("%d\n", column(b, argc - 1, 3));
    printf("%d\n", down(b, n, 3));
    printf("%ld\n", wide(b, n, 3));
    printf("%d\n", pair(b, n));
    printf("%d\n", diagonal(b, n));
    printf("%d\n", backwards(b, 0 - n, 250));
    printf("%d\n", leaves(b, n, b[5 * 16 + 5]));
    printf("%d\n", product(n, 0 - 9));
    printf("%d\n", wraps(b, quarter + argc));
    return 0;
}
