// A stored value is handed to the next round only where no store writes a byte of it in between.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// In `narrow_step` the store of the same round reaches into what the load reads, so the load stays.
//
// In `neighbour` the second store of a round comes after the load and is at another place. One load is left in the loop:
// that of `a[i + 1]`.
// CHECK-LABEL: # neighbour
// CHECK: mov    {{r[a-z0-9]+}},QWORD PTR [{{r[a-z0-9]+}}]
// CHECK: mov    {{r[a-z0-9]+}},QWORD PTR [{{.*}}+0x8]
// CHECK-NOT: mov    {{r[a-z0-9]+}},QWORD PTR [
// CHECK: j{{l|b|ne}}
//
// OUTPUT: 359651184396413 4464 2 4 3093 1553 18 24 13 11 9 9
// EXIT: 0
extern int printf(const char *f, ...);

struct wide { long v; } __attribute__((packed));

__attribute__((noinline)) long narrow_step(char *p, long n) {
    long sum = 0;
    for (long i = 0; i < n; i++) {
        ((struct wide *)(p + 4 * i + 4))->v = i * 0x100000003 + 7;
        sum = sum * 3 + ((struct wide *)(p + 4 * i))->v;
    }
    return sum;
}

__attribute__((noinline)) void neighbour(long *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] += 65536;
        long c = a[i] >> 16;
        a[i + 1] += c - 1;
        a[i] -= c << 16;
    }
}

// The second store changes what the next round reads, in some rounds.
__attribute__((noinline)) void twice(long *a, const long *c, int n) {
    for (int i = 0; i < n; i++) {
        long x = (a[i] * 3 + 1) & 4095;
        a[i + 1] = x;
        if (c[i]) a[i + 1] = x ^ 0x55;
    }
}

struct totals { long even; long odd; int last; };

__attribute__((noinline)) void fields(struct totals *t, const int *x, int n) {
    for (int i = 0; i < n; i++) {
        t->even += x[i] & 2;
        t->odd += x[i] & 1;
        t->last = x[i];
    }
}

int main(void) {
    char bytes[80] = {1, 2, 3, 4, 5, 6, 7};
    printf("%ld ", narrow_step(bytes, 9));
    long a[9] = {70000, 200000, 5, 131072, 65536, 9, 65535, 1, 4};
    neighbour(a, 8);
    printf("%ld %ld %ld ", a[0], a[4], a[8]);
    long b[9] = {1}, c[8] = {0, 1, 1, 0, 1, 0, 0, 1};
    twice(b, c, 8);
    printf("%ld %ld ", b[5], b[8]);
    int x[7] = {1, 2, 3, 6, 7, 8, 13};
    struct totals t = {10, 20, 0};
    fields(&t, x, 7);
    // The totals lie in the array they are the totals of.
    int self[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    fields((struct totals *)(self + 2), self, 9);
    printf("%ld %ld %d %d %d %d\n", t.even, t.odd, t.last, self[2], self[4], self[6]);
    return 0;
}
