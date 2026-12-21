// Signed zero, infinities, subnormals and truncating conversions.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
double half(double x) { return x / 2; }
int main(int argc, char** argv) {
    double nz = -0.0;
    printf("%f %f\n", nz, -nz);
    double z = argc - 1;
    double inf = 1.0 / z;
    printf("%f %f %d\n", inf, -inf, inf > 1e308);
    float f = 3.4e38f;
    printf("%e\n", (double)(f * 10));
    double d = 1e-310;
    printf("%e %e\n", d, d / 1e10);
    printf("%d\n", (int)-0.9);
    printf("%d\n", (int)2.9999999);
    printf("%ld\n", (long)-1e15);
    double acc = 0;
    for (int i = 1; i <= 100; i++) { acc += half(i) * (i % 3 ? 1 : -1); }
    printf("%.6f\n", acc);
    float fs = 0;
    for (int i = 0; i < 1000; i++) { fs += 0.1f; }
    printf("%.4f\n", fs);
    double dd = 3;
    printf("%d %d %d\n", dd == 3, dd != 3.0f, !dd);
    printf("%f\n", (float)1 / 3);
    return 0;
}

// OUTPUT: -0.000000 0.000000
// OUTPUT: inf -inf 1
// OUTPUT: inf
// OUTPUT: 1.000000e-310 9.999889e-321
// OUTPUT: 0
// OUTPUT: 2
// OUTPUT: -1000000000000000
// OUTPUT: 842.000000
// OUTPUT: 99.9990
// OUTPUT: 1 0 0
// OUTPUT: 0.333333
// EXIT: 0
