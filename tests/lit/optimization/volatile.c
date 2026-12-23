// Each volatile access happens, once, where it is written. A plain variable's second
// read would be forwarded, its overwritten store dropped, its loop's load hoisted, and
// the loop unrolled or vectorized.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # twice
// CHECK: mov    {{[a-z0-9]+}},DWORD PTR [rdi]
// CHECK: mov    {{[a-z0-9]+}},DWORD PTR [rdi]
// CHECK: ret
// CHECK-LABEL: # overwrite
// CHECK: mov    DWORD PTR [rdi],
// CHECK: mov    DWORD PTR [rdi],
// CHECK: ret
// CHECK-LABEL: # discard
// CHECK: movzx  {{[a-z0-9]+}},BYTE PTR [rdi]
// CHECK: ret
// CHECK-LABEL: # reread
// CHECK: mov    DWORD PTR [rdi],
// CHECK: mov    {{[a-z0-9]+}},DWORD PTR [rdi]
// CHECK: ret
// CHECK-LABEL: # sum
// CHECK-NOT: movdqu
// CHECK: ret
// CHECK-LABEL: # nest
// CHECK-NOT: movdqu
// CHECK: ret
// OUTPUT: 99 2 40 181
// OUTPUT: 7 8
// OUTPUT: 4
// OUTPUT: 6 7
// OUTPUT: 6.50
// OUTPUT: 46 110 11
// OUTPUT: 4
// EXIT: 0

extern int printf(char* fmt, ...);

volatile int ticks = 3;

struct Port {
    volatile int status;
    int data;
};

__attribute__((noinline)) int twice(volatile int* p) {
    return *p * 10 + *p;
}

__attribute__((noinline)) void overwrite(volatile int* p) {
    *p = 1;
    *p = 2;
}

__attribute__((noinline)) void discard(volatile unsigned char* p) {
    *p;
}

__attribute__((noinline)) int reread(volatile int* p, int v) {
    *p = v;
    return *p;
}

__attribute__((noinline)) int sum(volatile int* p, int n) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        s = s + p[i];
    }
    return s;
}

// A nest whose inner loop would be run four `j` at a time.
__attribute__((noinline)) void nest(int* d, volatile int* x, int n) {
    for (int j = 0; j < n; j = j + 1) {
        int t = 0;
        for (int k = 0; k < 3; k = k + 1) {
            t = t + x[k + j];
        }
        d[j] = t;
    }
}

// Nothing reads the result, and the call still has to happen.
__attribute__((noinline)) int touch(volatile int* p) {
    *p = 11;
    return 1;
}

__attribute__((noinline)) double scaled(volatile double* d, volatile float* f) {
    *d = *d * 2.0;
    *f = *f + 1.0;
    return *d + *f;
}

int main() {
    int a[8];
    for (int i = 0; i < 8; i = i + 1) {
        a[i] = i * i;
    }
    int x = twice(a + 3);
    overwrite(a);
    unsigned char c = 9;
    discard(&c);
    int y = reread(a + 1, 40);
    printf("%d %d %d %d\n", x, a[0], y, sum(a, 8));
    volatile int local = 5;
    local += 2;
    int before = local++;
    printf("%d %d\n", before, local);
    ticks = ticks + 1;
    printf("%d\n", ticks);
    struct Port port;
    port.status = 6;
    port.data = 7;
    struct Port copy;
    copy = port;
    printf("%d %d\n", copy.status, copy.data);
    double d = 1.5;
    float f = 2.5;
    printf("%.2f\n", scaled(&d, &f));
    int out[8];
    nest(out, a, 6);
    touch(a + 7);
    printf("%d %d %d\n", out[0], out[5], a[7]);
    int* volatile vp = a;
    printf("%d\n", vp[2]);
    return 0;
}
