// Every atomic builtin at every width, by value. A compare-exchange needs RAX for the
// expected value and hands the old one back there, so `crowded` keeps many values live
// across one. Narrow results come back zero-extended, as a load's do.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # bump
// CHECK: lock xadd
// CHECK: ret
// CHECK-LABEL: # publish
// CHECK: xchg
// CHECK: ret
// CHECK-LABEL: # full
// CHECK: mfence
// CHECK: ret
// CHECK-LABEL: # crowded
// CHECK: lock cmpxchg
// CHECK: ret
// OUTPUT: 40 42
// OUTPUT: 1 5
// OUTPUT: 2536
// OUTPUT: 5
// OUTPUT: 1636
// OUTPUT: 250004107
// OUTPUT: -30080 -8
// OUTPUT: 39 9
// OUTPUT: 9 39
// OUTPUT: 10 1
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) long bump(long* p, long by) {
    return __atomic_fetch_add(p, by, 5);
}

__attribute__((noinline)) void publish(int* p, int v) {
    __atomic_store_n(p, v, 5);
}

__attribute__((noinline)) int full(int* a, int* b) {
    *a = 1;
    __atomic_thread_fence(5);
    return *b;
}

__attribute__((noinline)) long crowded(long* p, long a, long b, long c, long d, long e) {
    long s = a * 3 + b;
    long t = b * 5 + c;
    long u = c * 7 + d;
    long v = d * 11 + e;
    long w = e * 13 + a;
    long seen = a;
    int won = __atomic_compare_exchange_n(p, &seen, b, 0, 5, 5);
    return s + t * 2 + u * 3 + v * 4 + w * 5 + a + b + c + d + e + seen * 100 + won * 1000;
}

__attribute__((noinline)) int bytes(unsigned char* p) {
    unsigned char was = __atomic_fetch_add(p, 10, 5);
    unsigned char then = __atomic_exchange_n(p, 200, 5);
    unsigned char want = 200;
    int won = __atomic_compare_exchange_n(p, &want, 7, 0, 5, 5);
    return was * 1000000 + then * 1000 + won * 100 + __atomic_load_n(p, 5);
}

__attribute__((noinline)) int shorts(short* p) {
    short was = __atomic_fetch_sub(p, 5, 5);
    short want = 1;
    int won = __atomic_compare_exchange_n(p, &want, 9, 0, 5, 5);
    return was * 10000 + want * 10 + won;
}

// An index walked while a loop retries, and an old value used after the next one.
__attribute__((noinline)) int fetch_max(int* p, int v) {
    int old = __atomic_load_n(p, 5);
    while (old < v) {
        if (__atomic_compare_exchange_n(p, &old, v, 0, 5, 5)) {
            return old;
        }
    }
    return old;
}

int main() {
    long l = 40;
    long first = bump(&l, 2);
    printf("%ld %ld\n", first, l);
    int i = 0;
    publish(&i, 77);
    int j = 5;
    int k = full(&i, &j);
    printf("%d %d\n", i, k);
    long m = 4;
    printf("%ld\n", crowded(&m, 4, 5, 6, 7, 8));
    printf("%ld\n", m);
    printf("%ld\n", crowded(&m, 4, 5, 6, 7, 8));
    unsigned char c = 250;
    printf("%d\n", bytes(&c));
    short s = -3;
    int mixed = shorts(&s);
    printf("%d %d\n", mixed, s);
    int peak = 3;
    int r = fetch_max(&peak, 9);
    r = r * 10 + fetch_max(&peak, 6);
    printf("%d %d\n", r, peak);
    int* q = &peak;
    int* other = __atomic_exchange_n(&q, &r, 5);
    printf("%d %d\n", *other, *q);
    // Results nobody reads still happen.
    __atomic_fetch_add(&peak, 1, 5);
    __atomic_exchange_n(&r, 1, 5);
    printf("%d %d\n", peak, r);
    return 0;
}
