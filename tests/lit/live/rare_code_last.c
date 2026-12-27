// What `__builtin_expect` says hardly ever happens is laid out behind the rest of the function.

// OUTPUT: 285 3 1
// OUTPUT: 45 9 10
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// CHECK-LABEL: # sum
// CHECK-NOT: call
// CHECK: ret
// CHECK: call
// CHECK-LABEL: # both
// CHECK-NOT: call
// CHECK: ret
// CHECK: call

extern int printf(char* fmt, ...);

int seen;

__attribute__((noinline)) long odd(long x) { seen = seen + 1; return x & 1; }

__attribute__((noinline)) long sum(long* v, long n) {
    long s = 0;
    for (long i = 0; i < n; i = i + 1) {
        if (__builtin_expect(v[i] < 0, 0)) {
            s = s + odd(v[i]);
        }
        s = s + v[i] * v[i];
    }
    return s;
}

// Both sides of a likely `&&` are likely, and the block both lead to otherwise is rare.
__attribute__((noinline)) long both(long a, long b) {
    if (__builtin_expect(a > 0 && b > 0, 1)) {
        return a * b;
    }
    return odd(a) + 9;
}

int main() {
    long v[10];
    for (long i = 0; i < 10; i = i + 1) { v[i] = i; }
    long s = sum(v, 10);
    v[3] = -3;
    long t = sum(v, 10) - s;
    printf("%ld %ld %d\n", s, t + 2, seen);
    printf("%ld %ld %ld\n", both(5, 9), both(0, 4), both(1, -4));
    return 0;
}
