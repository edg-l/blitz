// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// Floats in lanes of their own type, with the scalar loop's answer to the last bit.

extern int printf(char* fmt, ...);

// CHECK-LABEL: # stencil
// CHECK: addpd
// CHECK: mulpd
__attribute__((noinline)) void stencil(double* out, double* in, int n, double w) {
    for (int i = 1; i < n; i = i + 1) {
        out[i] = (in[i - 1] + in[i] + in[i + 1]) * w;
    }
}

// A NaN is not above the limit and stays, which `minps` does only with its operands this
// way round.
// CHECK-LABEL: # limit
// CHECK: minps
// CHECK-NOT: pand
__attribute__((noinline)) void limit(float* a, int n, float top) {
    for (int i = 0; i < n; i = i + 1) {
        float x = a[i];
        if (x > top) {
            x = top;
        }
        a[i] = x;
    }
}

// `<=` picks the other zero of two, which neither `minps` nor `maxps` does.
// CHECK-LABEL: # at_least
// CHECK: cmpleps
__attribute__((noinline)) void at_least(float* a, int n, float low) {
    for (int i = 0; i < n; i = i + 1) {
        float x = a[i];
        if (x <= low) {
            x = low;
        }
        a[i] = x;
    }
}

// The negated comparison is true of a NaN.
// CHECK-LABEL: # mark
// CHECK: cmpltps
__attribute__((noinline)) void mark(int* out, float* a, float* b, int n) {
    for (int i = 0; i < n; i = i + 1) {
        if (!(a[i] < b[i])) {
            out[i] = 1;
        } else {
            out[i] = 0;
        }
    }
}

// Each total is one element's own, added in the program's order.
// CHECK-LABEL: # columns
// CHECK: mulps
// CHECK: addps
__attribute__((noinline)) void columns(float* out, float* m, float* x, int n, int rows) {
    for (int j = 0; j < n; j = j + 1) {
        float s = (float)0.0;
        for (int i = 0; i < rows; i = i + 1) {
            s = s + m[i * n + j] * x[i];
        }
        out[j] = s;
    }
}

// One total over the loop, which another order would round differently.
// CHECK-LABEL: # total
// CHECK-NOT: addps
// CHECK: ret
__attribute__((noinline)) float total(float* a, int n) {
    float s = (float)0.0;
    for (int i = 0; i < n; i = i + 1) {
        s = s + a[i];
    }
    return s;
}

int main(int argc, char** argv) {
    double in[40];
    double out[40];
    float a[40];
    float b[40];
    float c[80];
    int m[40];
    double zero = argc - 1;
    for (int i = 0; i < 40; i = i + 1) {
        in[i] = (double)(i * 7 % 11) / 3;
        out[i] = 0;
        a[i] = (float)(i * 5 % 13 - 6);
        b[i] = (float)(i * 3 % 7 - 3);
        c[i] = (float)i / 7;
        c[i + 40] = (float)(i - 9) / 3;
    }
    a[2] = zero / zero;
    a[6] = zero * -1;
    a[9] = 1 / zero;
    stencil(out, in, 38, 0.1);
    printf("%.17g %.17g %.17g\n", out[1], out[20], out[37]);
    mark(m, a, b, 39);
    int bits = 0;
    for (int i = 0; i < 39; i = i + 1) {
        bits = (bits * 2 + m[i]) % 1000003;
    }
    printf("%d %d\n", m[2], bits);
    limit(a, 39, (float)4.0);
    printf("%d %g %g\n", a[2] == a[2], a[9], a[12]);
    at_least(a, 39, (float)0.0);
    printf("%g %d %g %g\n", 1 / a[6], a[2] == a[2], a[0], a[9]);
    columns(b, c, &c[50], 5, 3);
    printf("%.9g %.9g\n", b[1], b[4]);
    a[2] = 1;
    printf("%.9g\n", total(a, 39));
    return 0;
}

// OUTPUT: 0.33333333333333337 0.43333333333333335 0.60000000000000009
// OUTPUT: 1 274811
// OUTPUT: 0 4 2
// OUTPUT: inf 0 0 4
// OUTPUT: 2.19047618 3.0476191
// OUTPUT: 55
// EXIT: 0
