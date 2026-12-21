// float and double arithmetic, overflow to infinity and rounding.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
double avg(double* a, int n) { double s = 0; for (int i = 0; i < n; i++) { s += a[i]; } return s / n; }
float fmul(float a, float b) { return a * b; }
int main() {
    double arr[5];
    for (int i = 0; i < 5; i++) { arr[i] = i * 1.5; }
    printf("%f\n", avg(arr, 5));
    printf("%f\n", fmul(1.5f, 4.0f));
    double x = 1e300;
    printf("%e\n", x * 10);
    printf("%e\n", -x * 10);
    double y = 1.0 / 3.0;
    printf("%.17f\n", y);
    float f = 16777216.0f;
    printf("%f\n", f + 1.0f);
    double neg = -2.5;
    printf("%f %f\n", -neg, neg * -1);
    int i = 3;
    float g = i;
    g /= 2;
    printf("%f\n", g);
    double h = 5;
    h -= 0.25;
    printf("%f\n", h);
    printf("%d\n", 0.1 + 0.2 == 0.3);
    float ff = 0.1f;
    double dd = 0.1;
    printf("%d\n", ff == dd);
    return 0;
}

// OUTPUT: 3.000000
// OUTPUT: 6.000000
// OUTPUT: 1.000000e+301
// OUTPUT: -1.000000e+301
// OUTPUT: 0.33333333333333331
// OUTPUT: 16777216.000000
// OUTPUT: 2.500000 2.500000
// OUTPUT: 1.500000
// OUTPUT: 4.750000
// OUTPUT: 0
// OUTPUT: 0
// EXIT: 0
