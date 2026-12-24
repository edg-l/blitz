// The rest of the atomic operations. A processor has no instruction that returns the old
// value of a bit operation, so that is a loop, and one that returns nothing for when the old
// value is not wanted. A store with release order is a plain one.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # count
// CHECK-NOT: xadd
// CHECK: lock add
// CHECK: lock sub
// CHECK: lock or
// CHECK: lock and
// CHECK: lock xor
// CHECK: ret
//
// CHECK-LABEL: # take
// CHECK: lock cmpxchg
// CHECK-NEXT: jne
// CHECK: ret
//
// CHECK-LABEL: # release
// CHECK-NOT: xchg
// CHECK-NOT: mfence
// CHECK: ret
//
// CHECK-LABEL: # both
// CHECK: mfence
// CHECK: ret
//
// OUTPUT: 13 7
// OUTPUT: old 12 6 5 new 1 7 6
// OUTPUT: 90 165 240 15 -22
// OUTPUT: 9 5 14
// OUTPUT: 200 199 -1
// OUTPUT: 877
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void count(long* a, int* b, int by) {
    __atomic_fetch_add(a, 5, __ATOMIC_RELAXED);
    __atomic_sub_fetch(a, 2, __ATOMIC_ACQ_REL);
    __atomic_fetch_or(b, by, __ATOMIC_SEQ_CST);
    __atomic_and_fetch(b, 7, __ATOMIC_RELAXED);
    __atomic_fetch_xor(b, 0, __ATOMIC_RELAXED);
}

__attribute__((noinline)) int take(int* bits, int mask) {
    return __atomic_fetch_and(bits, ~mask, __ATOMIC_ACQUIRE);
}

__attribute__((noinline)) void release(int* data, int* ready, int v) {
    *data = v;
    __atomic_store_n(ready, 1, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}

__attribute__((noinline)) int both(int* a, int* b) {
    __atomic_store_n(a, 9, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return __atomic_load_n(b, __ATOMIC_RELAXED);
}

// Many values live across a loop that takes RAX and the scratch register.
__attribute__((noinline)) long crowded(long* p, long a, long b, long c, long d, long e) {
    long s = a * 3 + b;
    long t = b * 5 + c;
    long u = c * 7 + d;
    long v = d * 11 + e;
    long w = e * 13 + a;
    long old = __atomic_fetch_xor(p, a, 5);
    old = old * 10 + __atomic_fetch_or(p, old, 5);
    return s + t * 2 + u * 3 + v * 4 + w * 5 + a + b + c + d + e + old;
}

int main() {
    long a = 10;
    int b = 3;
    count(&a, &b, 12);
    printf("%ld %d\n", a, b);

    int bits = 12;
    int o1 = take(&bits, 8);
    bits = 6;
    int o2 = __atomic_fetch_xor(&bits, 3, 5);
    int o3 = __atomic_fetch_or(&bits, 2, 5);
    int n1 = __atomic_and_fetch(&bits, 9, 5);
    int n2 = __atomic_or_fetch(&bits, 6, 5);
    int n3 = __atomic_xor_fetch(&bits, 1, 5);
    printf("old %d %d %d new %d %d %d\n", o1, o2, o3, n1, n2, n3);

    // Narrow ones, whose neighbours stay as they are.
    unsigned char c[4];
    c[0] = 90;
    c[1] = 255;
    c[2] = 240;
    c[3] = 15;
    unsigned char was = __atomic_fetch_xor(&c[1], 90, 5);
    char low = (char)__atomic_and_fetch(&c[1], 170, 5);
    c[1] = was - 90;
    printf("%d %d %d %d %d\n", c[0], c[1], c[2], c[3], low + 74);

    int data = 0;
    int ready = 0;
    release(&data, &ready, 14);
    int five = 5;
    int read = both(&ready, &five);
    printf("%d %d %d\n", ready, read, data);

    unsigned char edge = 200;
    unsigned char first = __atomic_fetch_sub(&edge, 1, 5);
    short below = 0;
    short sum = __atomic_sub_fetch(&below, 1, 5);
    printf("%d %d %d\n", first, edge, sum);

    long x = 21;
    printf("%ld\n", crowded(&x, 1, 2, 3, 4, 5));
    return 0;
}
