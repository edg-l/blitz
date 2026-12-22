// Reductions over every operation that reassociates: a sum, and, or and xor
// accumulate a vector of partial results and fold them once at the exit, each
// starting from its operation's identity (all ones for `and`). A sum of
// sign-extended shorts is summed eight at a time by `pmaddwd` against ones.
// A step masked by a constant is a reduction too when the mask commutes with
// the operation: any mask for xor, the low bits for a sum (a sum modulo a
// power of two). `& 1020` keeps bits a carry from below reaches, so that sum
// stays scalar.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # bits
// CHECK-DAG: pand
// CHECK-DAG: por
// CHECK-DAG: pxor
// CHECK-LABEL: # shorts
// CHECK: pmaddwd
// CHECK-LABEL: # masked
// CHECK: paddd
// CHECK: pxor
// CHECK-LABEL: # carried
// CHECK-NOT: paddd
// CHECK-LABEL: # main
// OUTPUT: 0 1023 684
// OUTPUT: 55550
// OUTPUT: 63117 513
// OUTPUT: 236
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void bits(int* a, int* out) {
    int all = -1;
    int any = 0;
    int parity = 0;
    for (int i = 0; i < 99; i = i + 1) {
        all = all & a[i];
        any = any | a[i];
        parity = parity ^ a[i];
    }
    out[0] = all;
    out[1] = any;
    out[2] = parity;
}

__attribute__((noinline)) int shorts(short* h) {
    int total = 0;
    for (int i = 0; i < 101; i = i + 1) {
        total = total + (int)h[i];
    }
    return total;
}

__attribute__((noinline)) void masked(int* a, int* out) {
    int sum = 1048575;
    int mix = 77;
    for (int i = 0; i < 99; i = i + 1) {
        sum = (sum + a[i] * 7) & 65535;
        mix = (mix ^ a[i]) & 3855;
    }
    out[0] = sum;
    out[1] = mix;
}

__attribute__((noinline)) int carried(int* a) {
    int s = 0;
    for (int i = 0; i < 99; i = i + 1) {
        s = (s + a[i]) & 1020;
    }
    return s;
}

int main(int argc, char** argv) {
    int a[99];
    short h[101];
    for (int i = 0; i < 99; i = i + 1) {
        a[i] = (i * 37 + argc) & 1023;
    }
    for (int i = 0; i < 101; i = i + 1) {
        h[i] = (short)(i * 211 - 10000 - argc);
    }
    int out[3];
    bits(a, out);
    printf("%d %d %d\n", out[0], out[1], out[2]);
    printf("%d\n", shorts(h) + 101 * argc);
    masked(a, out);
    printf("%d %d\n", out[0], out[1]);
    printf("%d\n", carried(a));
    return 0;
}
