// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// A loop's step is ordered with its body, and goes after whatever still needs the
// register it is written over.

extern int printf(char* fmt, ...);

// A load is an operand of an addition, so its pointer steps after that.
__attribute__((noinline)) void smooth(double *out, double *in, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (in[i] + in[i + 1] + in[i + 2]) * 0.5;
    }
}

__attribute__((noinline)) int twice(int x) {
    return x * 2;
}

// `far` is computed after the call, not kept in memory across it.
__attribute__((noinline)) double after_call(int n, int k) {
    double total = 0.0;
    for (int i = 0; i < n; i = i + 1) {
        int t = twice(i);
        double far = (double)(i + k);
        for (int j = 0; j < 3; j = j + 1) {
            total = total + far * (double)(t + j);
        }
    }
    return total;
}

int main() {
    double in[10];
    double out[8];
    for (int i = 0; i < 10; i = i + 1) {
        in[i] = (double)(i * i);
    }
    smooth(out, in, 8);
    printf("%.1f %.1f %.1f\n", out[0], out[3], out[7]);
    printf("%.1f\n", after_call(5, 3));
    return 0;
}

// CHECK-LABEL: # smooth
// CHECK: addsd  {{xmm[0-9]+}},QWORD PTR
// CHECK: mulsd

// OUTPUT: 2.5 25.0 97.0
// OUTPUT: 435.0
// EXIT: 0
