// RUN: %tinyc %s --emit-asm 2>&1 | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// OUTPUT: 33 0 -7832 8582 0 3 3 74 21
// EXIT: 0
// A load that every round of a loop repeats is made once in front of it, where nothing in the
// loop writes what it reads. Where the loop may not run at all, neither may the load.

int printf(char *f, ...);

struct list { int *data; long n; };

// CHECK-LABEL: # total
// CHECK: jge
// CHECK-NOT: QWORD PTR [rdi
// CHECK: jl
// CHECK: ret
__attribute__((noinline)) long total(struct list *l) {
    long sum = 0;
    for (long i = 0; i < l->n; i++) sum += l->data[i] ^ i;
    return sum;
}

// The local array is no part of what `a` and `b` point to: three memory operands are left, one of
// them the sum's own place.
// CHECK-LABEL: # product
// CHECK: imul
// CHECK-NEXT: add    QWORD PTR [
// CHECK: ret
__attribute__((noinline)) long product(long *a, long *b) {
    long t[15];
    for (int i = 0; i < 15; i++) t[i] = 0;
    for (long i = 0; i < 8; i++) for (long j = 0; j < 8; j++) t[i + j] += a[i] * b[j];
    long x = 0;
    for (int i = 0; i < 15; i++) x ^= t[i] * (i + 1);
    return x;
}

// A null pointer behind a loop that does not run.
__attribute__((noinline)) int scaled(int *a, int n, int *by) {
    int sum = 0;
    for (int i = 0; i < n; i++) sum = sum * 3 + a[i] * *by;
    return sum;
}

// The store may be to the bound, or to the pointer.
__attribute__((noinline)) long shrinking(struct list *l, long *n) {
    long rounds = 0;
    for (long i = 0; i < l->n; i++) { *n = *n - 1; rounds++; }
    return rounds;
}

int seen;
__attribute__((noinline)) void touch(int *p) { seen++; *p += seen; }

// The call may write what `p` points to, and what it was given.
__attribute__((noinline)) int through_call(int *p, int n) {
    int local = 5, sum = 0;
    for (int i = 0; i < n; i++) { sum += *p + local; touch(p); touch(&local); }
    return sum;
}

int main() {
    int d[6] = {5, -3, 8, 1, 9, 2};
    long a[8], b[8];
    for (int i = 0; i < 8; i++) { a[i] = i * i - 7; b[i] = 11 - i * 3; }
    struct list l = {d, 6}, none = {0, 0};
    printf("%ld %ld %ld ", total(&l), total(&none), product(a, b));
    int by = 7;
    printf("%d %d ", scaled(d, 6, &by), scaled(0, 0, 0));
    long rounds = shrinking(&l, &l.n);
    printf("%ld %ld ", rounds, l.n);
    int sum = through_call(d, 4);
    printf("%d %d\n", sum, d[0]);
    return 0;
}
