// A load, one operation and a store back to the same address are one
// instruction. The value stored is not read again, so nothing needs it in a
// register; `keeps_value` returns it, so there the three stay apart.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # column_add
// CHECK: add    DWORD PTR [{{.*}}],{{[a-z0-9]+}}
// CHECK-LABEL: # counters
// CHECK-DAG: add    DWORD PTR [{{.*}}],0x1
// CHECK-DAG: xor    QWORD PTR [{{.*}}],{{[a-z0-9]+}}
// CHECK-LABEL: # keeps_value
// CHECK-NOT: add    DWORD PTR
// CHECK: ret
// OUTPUT: 11 22 33 6 -3 9
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int column_add(int* b, int* a, int n) {
    for (int i = 0; i < n; i = i + 1) {
        b[i * 8] = b[i * 8] + a[i];
    }
    return 0;
}

__attribute__((noinline)) int counters(int* c, long* h, long x) {
    c[2] = c[2] + 1;
    h[1] = h[1] ^ x;
    return 0;
}

__attribute__((noinline)) int keeps_value(int* c, int x) {
    c[0] = c[0] + x;
    return c[0];
}

int main(int argc, char** argv) {
    int b[24];
    int a[3];
    long h[2];
    for (int i = 0; i < 24; i = i + 1) {
        b[i] = i / 8 + 1;
    }
    a[0] = 10;
    a[1] = 20;
    a[2] = 30;
    h[1] = 5;
    column_add(b, a, 3);
    b[2] = 5;
    counters(b, h, 0 - 8);
    int k = keeps_value(&b[3], 8);
    printf("%d %d %d %d %d %d\n", b[0], b[8], b[16], b[2], (int)h[1], k);
    return 0;
}
