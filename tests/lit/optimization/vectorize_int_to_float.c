// Integers are converted to floats a vector at a time. A double is twice as wide as the
// integer it comes from, so four of them take two vectors. The two pointers step differently,
// so the loop asks on entry whether the bytes they reach are apart.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 1073741824.0 1025023606.0 1346675758.0 1470132548.0
// OUTPUT: 8388608.0 -499501632.0 735066240.0
// OUTPUT: 1789569706.6667 1995331023.6667 -841960146.0000 2450220926.0000
// OUTPUT: 1320655405.5 1470132549.5 111 2223
// OUTPUT: 1197198613.0 3295964026.0 1470132510.0
// EXIT: 0
//
// CHECK-LABEL: # to_doubles
// CHECK: cvtdq2pd
// CHECK: pshufd {{.*}}0xee
// CHECK: cvtdq2pd
// CHECK-LABEL: # to_floats
// CHECK: cvtdq2ps
// CHECK-LABEL: # scale
// CHECK: divpd
// CHECK: divpd
// CHECK-LABEL: # both
// CHECK: addpd
// CHECK: addpd
// CHECK-LABEL: # from_unsigned
// CHECK-NOT: cvtdq2pd
// CHECK-LABEL: # main

extern int printf(char* fmt, ...);

__attribute__((noinline)) void to_doubles(double* out, int* a, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (double)(a[i] + i);
    }
}

__attribute__((noinline)) void to_floats(float* out, int* a, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (float)a[i] * 0.5f;
    }
}

// The conversion meets doubles that are loaded and one that every element shares.
__attribute__((noinline)) void scale(double* out, double* in, int* a, double k, int n) {
    for (int i = n - 1; i >= 0; i = i - 1) {
        out[i] = in[i] * k - (double)a[i] / 3.0;
    }
}

// Doubles and ints stored by one loop, with a sum of the ints.
__attribute__((noinline)) int both(double* out, int* b, double* in, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        out[i] = in[i] + 1.5;
        b[i] = i * 3;
        sum = sum + b[i];
    }
    return sum;
}

// An unsigned int over 2^31 is a number no signed lane holds.
__attribute__((noinline)) void from_unsigned(double* out, unsigned int* a, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (double)a[i];
    }
}

int main(int argc, char** argv) {
    int a[40];
    unsigned int u[40];
    double d[40];
    double e[40];
    float f[40];
    for (int i = 0; i < 40; i = i + 1) {
        a[i] = (i * 123456789) ^ (argc << 30);
        u[i] = (unsigned int)a[i];
        e[i] = 0.25;
    }
    a[3] = 16777217;
    to_doubles(&d[0], &a[0], 39);
    printf("%.1f %.1f %.1f %.1f\n", d[0], d[17], d[37], d[38]);
    to_floats(&f[0], &a[0], 39);
    printf("%.1f %.1f %.1f\n", (double)f[3], (double)f[18], (double)f[38]);
    scale(&e[0], &d[0], &a[0], 2.0, 39);
    printf("%.4f %.4f %.4f %.4f\n", e[0], e[1], e[22], e[38]);
    int sum = both(&e[0], &a[0], &d[0], 39);
    printf("%.1f %.1f %d %d\n", e[2], e[38], a[37], sum);
    from_unsigned(&d[0], &u[0], 39);
    printf("%.1f %.1f %.1f\n", d[1], d[18], d[38]);
    return 0;
}
