// Floating comparisons, NaN included, as values and as branch conditions.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    double z = 0.0;
    double nan = z / z;
    printf("%d %d %d %d\n", nan == nan, nan != nan, nan < 1.0, nan >= 1.0);
    printf("%d %d\n", !(nan < 1.0), !(nan > 1.0));
    if (nan == nan) { printf("eq\n"); } else { printf("ne\n"); }
    if (nan < 0.0) { printf("lt\n"); } else { printf("nlt\n"); }
    double a = 1.5;
    double b = -1.5;
    printf("%d %d %d\n", a > b, a <= b, a == -b);
    float fz = 0.0f;
    float fn = fz / fz;
    printf("%d %d\n", fn == fn, fn != fn);
    double negz = -0.0;
    printf("%d\n", negz == 0.0);
    double x = a ? 2.0 : 3.0;
    printf("%f\n", x);
    printf("%d\n", !z);
    printf("%d\n", nan ? 1 : 0);
    int cnt = 0;
    while (nan < 5.0) { cnt = cnt + 1; if (cnt > 3) { break; } }
    printf("%d\n", cnt);
    return 0;
}

// OUTPUT: 0 1 0 0
// OUTPUT: 1 1
// OUTPUT: ne
// OUTPUT: nlt
// OUTPUT: 1 0 1
// OUTPUT: 0 1
// OUTPUT: 1
// OUTPUT: 2.000000
// OUTPUT: 1
// OUTPUT: 1
// OUTPUT: 0
// EXIT: 0
