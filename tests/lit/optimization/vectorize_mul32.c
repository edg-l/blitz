// A product of two 32-bit lanes, which SSE2 has no instruction for: built from
// `pmuludq` on lanes 0 and 2, again on the operands shifted down a dword, and
// the low dwords gathered back. `products` multiplies two arrays; `weighted`
// sums `a[i] * ((i & 3) + 1)`, a factor that changes every lane.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # products
// CHECK: pmuludq
// CHECK-LABEL: # weighted
// CHECK: pmuludq
// CHECK-LABEL: # main
// OUTPUT: 2519
// OUTPUT: 516851
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void products(int* a, int* b, int* out) {
    for (int i = 0; i < 101; i = i + 1) {
        out[i] = a[i] * b[i];
    }
}

__attribute__((noinline)) int weighted(int* a) {
    int s = 0;
    for (int i = 0; i < 101; i = i + 1) {
        s = s + a[i] * ((i & 3) + 1);
    }
    return s;
}

int main(int argc, char** argv) {
    int a[101];
    int b[101];
    int out[101];
    for (int i = 0; i < 101; i = i + 1) {
        a[i] = i * 41 + argc;
        b[i] = 70001 - i * 977 * argc;
    }
    products(a, b, out);
    int h = 0;
    for (int i = 0; i < 101; i = i + 1) {
        h = (h * 31 + out[i]) & 1048575;
    }
    printf("%d\n", h);
    printf("%d\n", weighted(a));
    return 0;
}
