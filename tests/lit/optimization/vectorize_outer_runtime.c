// A nest whose length only the running program knows, a vector of outer iterations at a
// time. Behind pointers, the bytes the inner loop reads and the bytes the nest writes
// are compared as ranges on entry, and the scalar nest runs where they meet.
//
// `product` is run with its target at every distance from the rows it reads: before
// them, inside them, one element off either end, and after them.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # product
// CHECK: cmovae
// CHECK: pmuludq
// CHECK: ret
// CHECK-LABEL: # local
// CHECK: pmuludq
// CHECK: ret
// CHECK-LABEL: # squares
// CHECK-NOT: pmuludq
// CHECK: ret
// OUTPUT: 1044748
// OUTPUT: 358932
// OUTPUT: 832652
// OUTPUT: 1029780
// OUTPUT: 882700
// OUTPUT: 803610
// OUTPUT: 584218
// OUTPUT: 1041875
// OUTPUT: 720652
// OUTPUT: 176898
// OUTPUT: 771752
// OUTPUT: 822602
// OUTPUT: 558604
// OUTPUT: 714004
// OUTPUT: 140 190 0
// OUTPUT: 0
// OUTPUT: 193562
// OUTPUT: 336394
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void product(int* d, int* x, int* y, int n, int m, int w) {
    for (int j = 0; j < n; j = j + 1) {
        int t = 0;
        for (int k = 0; k < m; k = k + 1) {
            t = t + x[k] * y[k * w + j];
        }
        d[j] = t & 4095;
    }
}

__attribute__((noinline)) int local(int n, int seed) {
    int a[100];
    int b[100];
    int c[100];
    for (int i = 0; i < 100; i = i + 1) {
        a[i] = i * seed & 63;
        b[i] = i * 5 & 31;
        c[i] = 0;
    }
    for (int i = 0; i < n; i = i + 1) {
        for (int j = 0; j < n; j = j + 1) {
            int sum = 0;
            for (int k = 0; k < n; k = k + 1) {
                sum = sum + a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = sum;
        }
    }
    int h = 0;
    for (int i = 0; i < 100; i = i + 1) {
        h = h * 31 + c[i] & 1048575;
    }
    return h;
}

// Not linear in `k`, so its ends say nothing of what lies between them.
__attribute__((noinline)) void squares(int* d, int* x, int* y, int n, int m) {
    for (int j = 0; j < n; j = j + 1) {
        int t = 0;
        for (int k = 0; k < m; k = k + 1) {
            t = t + x[k] * y[k * k + j];
        }
        d[j] = t & 4095;
    }
}

int main() {
    int a[32];
    int b[32];
    for (int off = 0; off < 14; off = off + 1) {
        for (int i = 0; i < 32; i = i + 1) {
            a[i] = i * 7 + 3;
            b[i] = i + 1;
        }
        product(a + off, b, a + 4, 4, 2, 4);
        int h = 0;
        for (int i = 0; i < 32; i = i + 1) {
            h = h * 31 + a[i] & 1048575;
        }
        printf("%d\n", h);
    }
    product(a, b, a + 8, 0, 2, 4);
    product(a, b, a + 8, 7, 0, 4);
    squares(a, b, b + 8, 6, 4);
    printf("%d %d %d\n", a[0], a[5], a[6]);
    for (int n = 0; n < 11; n = n + 5) {
        printf("%d\n", local(n, 7));
    }
    return 0;
}
