// Loops whose limit or start is known only when the program runs are done a
// vector at a time up to `max(n, init) - (lanes - 1)`: a parameter, a loaded
// length, either order of the comparison, an inclusive limit, and a runtime
// start counting down. A length near the type's minimum runs no iteration, and
// subtracting from it must not wrap into one.
//
// `find` leaves early, so a limit of 2^63 - 1 is a program that means it: the
// exit test must not become a comparison of addresses that wrap.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # sum
// CHECK: paddd
// CHECK-LABEL: # loaded
// CHECK: paddd
// CHECK-LABEL: # swapped
// CHECK: paddd
// CHECK-LABEL: # inclusive
// CHECK: paddd
// CHECK-LABEL: # down
// CHECK: paddd
// CHECK-LABEL: # iota
// CHECK: paddd
// CHECK-LABEL: # main
// OUTPUT: 0 1 3 6 10 15 21 28 36 45
// OUTPUT: 0 0 0 0
// OUTPUT: 45 45 45 45
// OUTPUT: 10 11 12 18 0
// OUTPUT: 6 -1 -1
// EXIT: 0

extern int printf(char* fmt, ...);

int length = 9;

__attribute__((noinline)) int sum(int* p, long n) {
    int s = 0;
    for (long i = 0; i < n; i = i + 1) {
        s = s + p[i];
    }
    return s;
}

__attribute__((noinline)) int loaded(int* p) {
    int n = length;
    int s = 0;
    for (int i = 0; i < n + 1; i = i + 1) {
        s = s + p[i];
    }
    return s;
}

__attribute__((noinline)) int swapped(int* p, int n) {
    int s = 0;
    for (int i = 0; n > i; i = i + 1) {
        s = s + p[i];
    }
    return s;
}

__attribute__((noinline)) int inclusive(int* p, int n) {
    int s = 0;
    for (int i = 0; i <= n; i = i + 1) {
        s = s + p[i];
    }
    return s;
}

__attribute__((noinline)) int down(int* p, long n) {
    int s = 0;
    for (long i = n - 1; i >= 0; i = i - 1) {
        s = s + p[i];
    }
    return s;
}

__attribute__((noinline)) void iota(int* p, int from, int n) {
    for (int i = from; i < n; i = i + 1) {
        p[i] = i + 10;
    }
}

__attribute__((noinline)) long find(int* p, long n, int x) {
    for (long i = 0; i < n; i = i + 1) {
        if (p[i] == x) {
            return i;
        }
    }
    return 0 - 1;
}

int main(int argc, char** argv) {
    int a[10];
    for (int i = 0; i < 10; i = i + 1) {
        a[i] = i * argc;
    }
    long min = (0 - 9223372036854775807) - 1;
    int imin = (0 - 2147483647) - 1;
    for (int n = 1; n < 10; n = n + 1) {
        printf("%d ", sum(a, (long)n));
    }
    printf("%d\n", sum(a, 10));
    printf("%d %d %d %d\n", sum(a, min), sum(a, min + 2), swapped(a, imin), inclusive(a, 0 - 1));
    printf("%d %d %d %d\n", loaded(a), swapped(a, 10), inclusive(a, 9), down(a, 10));
    long found = find(a, 9223372036854775807, 6);
    long past = find(a, 0, 6);
    long before = find(a, min, 6);
    int b[10];
    b[9] = 0;
    iota(b, 0, 9);
    iota(b, 3, imin);
    printf("%d %d %d %d %d\n", b[0], b[1], b[2], b[8], b[9]);
    printf("%d %d %d\n", (int)found, (int)past, (int)before);
    return 0;
}
