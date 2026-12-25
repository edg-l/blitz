// A total that is converted before the only call after its loop has a register for the whole
// loop. A call takes every XMM register, but only from values read after it.

// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// CHECK: addsd  {{xmm[0-9]+}},QWORD PTR [rsp+
// CHECK-NOT: movsd  QWORD PTR
// CHECK: call
// OUTPUT: 2016
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void fill(double* a, int n) {
    for (int i = 0; i < n; i = i + 1) {
        a[i] = (double)i;
    }
}

int main() {
    double a[64];
    fill(a, 64);
    double sum = 0.0;
    for (int i = 0; i < 64; i = i + 1) {
        sum = sum + a[i];
    }
    printf("%d\n", (int)sum);
    return 0;
}
