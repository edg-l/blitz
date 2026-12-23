// PASSES: -closed-form
// Functions that call each other in tail position become one loop.
//
// `odd` is inlined into `even`, which then calls only itself. `first`, `second` and
// `third` do the same as a cycle of three with two ways round. `keep` passes the address
// of its own array on, and `other` passes it back: the frames must stay apart, so the
// calls stay.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # even
// CHECK-NOT: <odd>
// CHECK: ret
// CHECK-LABEL: # first
// CHECK-NOT: <second>
// CHECK-NOT: <third>
// CHECK: ret
// CHECK-LABEL: # keep
// CHECK: call

extern int printf(char* fmt, ...);

int odd(int n, int acc);
__attribute__((noinline)) int even(int n, int acc) {
    if (n <= 0) {
        return acc;
    }
    return odd(n - 1, (acc + n) & 65535);
}
int odd(int n, int acc) {
    if (n <= 0) {
        return acc + 1;
    }
    return even(n - 1, (acc ^ n) & 65535);
}

int second(int n, int a, int b);
int third(int n, int a, int b);
__attribute__((noinline)) int first(int n, int a, int b) {
    if (n <= 0) {
        return a * 3 + b;
    }
    return second(n - 1, b, a + 1);
}
int second(int n, int a, int b) {
    if ((b & 3) == 1) {
        return first(n - 2, a, b + 5);
    }
    return third(n, a + 2, b);
}
int third(int n, int a, int b) {
    return first(n - 1, b & 1023, a & 1023);
}

int other(int n, int* q);
__attribute__((noinline)) int keep(int n, int* q) {
    int a[2];
    a[0] = n;
    a[1] = q[0];
    if (n <= 0) {
        return q[0] * 10 + q[1];
    }
    return other(n - 1, a);
}
int other(int n, int* q) {
    return keep(n, q);
}

int main(int argc, char** argv) {
    int q[2];
    q[0] = 7;
    q[1] = 9;
    printf("%d %d\n", even(argc * 9, 5), even(argc * 40, 1));
    printf("%d %d\n", first(argc * 11, 2, 3), first(argc * 50, 1, 1));
    printf("%d\n", keep(argc * 5, q));
    return 0;
}
