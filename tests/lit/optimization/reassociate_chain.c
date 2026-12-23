// What the previous round left is added last, so the next round waits for one
// operation and not for every term.
//
// `carried` keeps `a[i - 1]` in a register, and the load joins `k` before it. `minus`
// has terms that are subtracted, one of them the first the source adds. `shared` prints a
// partial sum's total too, so its order stays. `lanes` adds four vectors a round, and
// `product` and `bits` do the same for a multiply and an exclusive or.

// OUTPUT: 887
// OUTPUT: -113899
// OUTPUT: 41837 93844
// OUTPUT: 523776
// OUTPUT: 339969899
// OUTPUT: 361080284
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s

extern int printf(char* fmt, ...);

// CHECK-LABEL: # carried
// CHECK: mov    {{[a-z0-9]+}},DWORD PTR [rsp+
// CHECK-NEXT: add    {{[a-z0-9]+}},{{[a-z0-9]+}}
// CHECK-NEXT: add    {{[a-z0-9]+}},{{[a-z0-9]+}}
// CHECK-NEXT: and    {{[a-z0-9]+}},0x3ff
__attribute__((noinline)) int carried(int n, int k) {
    int a[64];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (i * 5 + k) & 63;
    }
    for (int i = 1; i < n; i = i + 1) {
        a[i] = (a[i] + a[i - 1] + k) & 1023;
    }
    return a[n - 1];
}

__attribute__((noinline)) int minus(int* a, int* b, int n, int k) {
    int s = 7;
    for (int i = 0; i < n; i = i + 1) {
        s = k - a[i] + s - b[i];
        a[i] = s ^ i;
    }
    return s;
}

__attribute__((noinline)) int shared(int* a, int* b, int n) {
    int s = 0;
    int t = 0;
    for (int i = 0; i < n; i = i + 1) {
        int part = s + a[i];
        t = t ^ part;
        s = (part + b[i]) & 65535;
        a[i] = s;
    }
    printf("%d %d\n", s, t);
    return s;
}

// CHECK-LABEL: # lanes
// CHECK: movdqu {{.*}}+0x30]
// CHECK-NEXT: paddd
// CHECK-NEXT: paddd
// CHECK-NEXT: add
__attribute__((noinline)) int lanes(int* a) {
    int s = 0;
    for (int i = 0; i < 1024; i = i + 1) {
        s = s + a[i];
    }
    return s;
}

__attribute__((noinline)) int product(int* a, int* b, int n) {
    unsigned int p = 1;
    for (int i = 0; i < n; i = i + 1) {
        p = p * (a[i] | 1) * (b[i] | 1);
        b[i] = p;
    }
    return p & 1073741823;
}

__attribute__((noinline)) int bits(int* a, int* b, int n) {
    int x = 0;
    for (int i = 0; i < n; i = i + 1) {
        x = x ^ a[i] ^ b[i] ^ n;
        b[i] = x;
    }
    return x;
}

int main(int argc, char** argv) {
    int a[1024];
    int b[1024];
    for (int i = 0; i < 1024; i = i + 1) {
        a[i] = i;
        b[i] = i * argc + 3;
    }
    printf("%d\n", carried(60 + argc, argc));
    int sum = lanes(a);
    printf("%d\n", minus(a, b, 336 + argc, argc));
    shared(a, b, 500);
    printf("%d\n", sum);
    printf("%d\n", product(a, b, 40 + argc));
    printf("%d\n", bits(a, b, 77));
    return 0;
}
