// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// A total kept behind a pointer, and an element made from the one before it, take the value the
// last round stored from a register. The store stays, so an array that overlaps it reads
// what it should. The first load runs only when the loop does, since the pointer may be null
// where it does not.
//
// CHECK-LABEL: # total
// CHECK: mov    DWORD PTR [rdi],{{[a-z0-9]+}}
// CHECK-NOT: PTR [rdi]
// CHECK: ret
// CHECK-LABEL: # running
// CHECK: add    {{[a-z0-9]+}},{{[a-z0-9]+$}}
// CHECK: ret
// CHECK-LABEL: # sometimes
// CHECK: ,DWORD PTR [rdi]
// CHECK-LABEL: # two_stores
// CHECK: j
// CHECK: ,DWORD PTR [rdi]
// CHECK-LABEL: # at_least_once
// CHECK: mov    DWORD PTR [rdi],{{[a-z0-9]+}}
// CHECK-NOT: PTR [rdi]
// CHECK: ret
// CHECK-LABEL: # main
// OUTPUT: 54743 120 27340 14037985 438 247.5
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void total(int* at, short* a, int n) {
    for (int i = 0; i < n; i = i + 1) *at = *at + (a[i] ^ i);
}

__attribute__((noinline)) void running(int* g, int n) {
    for (int i = 1; i < n; i = i + 1) g[i] = (g[i] + g[i - 1]) & 1023;
}

__attribute__((noinline)) void floats(double* at, double* a, int n) {
    for (int i = 0; i < n; i = i + 1) *at = *at + a[i];
}

// Only some rounds store.
__attribute__((noinline)) void sometimes(int* at, int* a, int n) {
    for (int i = 0; i < n; i = i + 1) {
        if (a[i] & 1) *at = (*at + a[i]) & 65535;
    }
}

// The second store may be to the same place.
__attribute__((noinline)) void two_stores(int* at, int* b, int* a, int n) {
    for (int i = 0; i < n; i = i + 1) {
        *at = (*at + a[i]) & 65535;
        *b = i;
    }
}

// The load comes after the store and reads this round's value.
__attribute__((noinline)) int after(int* at, int* a, int n) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        *at = a[i] + i;
        s = (s + *at) & 65535;
    }
    return s;
}

// The loop inside stores there more than once a round.
__attribute__((noinline)) void nested(int* at, int* a, int n, int m) {
    for (int i = 0; i < n; i = i + 1) {
        int was = *at;
        for (int k = 0; k < m; k = k + 1) *at = (*at + a[k]) & 65535;
        *at = (*at ^ was) + 1;
    }
}

// The first round runs whatever `n` is.
__attribute__((noinline)) void at_least_once(int* at, int* a, int n) {
    int i = 0;
    do {
        *at = (*at * 3 + a[i]) & 65535;
        i = i + 1;
    } while (i < n);
}

int main(int argc, char** argv) {
    int a[40];
    short s[40];
    double d[40];
    int t = 5, u = 9;
    double f = 0.5;
    for (int i = 0; i < 40; i = i + 1) {
        a[i] = i * 7 + 3;
        s[i] = (short)(i * 311 - 4000);
        d[i] = i * 0.25;
    }
    total((int*)0, s, 0);
    floats((double*)0, d, 0);
    running((int*)0, 1);
    total(&t, s, 40);
    // The total is two elements of the array it adds up.
    total((int*)&s[10], s, 40);
    running(a, 40);
    // It is one of the elements, before and after it was read.
    sometimes(&a[7], a, 40);
    floats(&d[20], d, 40);
    floats(&f, d, 40);
    two_stores(&t, &u, a, 40);
    two_stores(&u, &u, a, 40);
    int r = after(&a[30], a, 40);
    nested(&t, a, 9, 11);
    nested(&a[3], a, 5, 8);
    at_least_once(&u, a, 0);
    at_least_once(&a[2], a, 17);
    int sum = 0;
    for (int i = 0; i < 40; i = i + 1) sum = (sum * 31 + a[i] + s[i]) & 16777215;
    printf("%d %d %d %d %g %g\n", t, u, r, sum, f, d[20]);
    return 0;
}
