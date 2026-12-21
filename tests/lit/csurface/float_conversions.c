// Conversions between integers and floating types in both directions (C17 6.3.1.4-5).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    double d = -3.7;
    printf("%d %d\n", (int)d, (int)-d);
    float f = 2.5f;
    printf("%d %f\n", (int)f, f * 2);
    unsigned u = 4000000000u;
    printf("%f\n", (double)u);
    unsigned long ul = 18000000000000000000ul;
    printf("%f\n", (double)ul);
    long l = -5;
    printf("%f\n", (double)l);
    double big = 3000000000.0;
    printf("%u\n", (unsigned)big);
    double big2 = 10000000000000000000.0;
    printf("%lu\n", (unsigned long)big2);
    char c = -5;
    printf("%f\n", (double)c);
    unsigned char uc = 250;
    printf("%f\n", (float)uc);
    float g = 1.0f / 3.0f;
    double h = g;
    printf("%.10f\n", h);
    double q = 0.1;
    float r = (float)q;
    printf("%.10f\n", r);
    int i = 7;
    printf("%f\n", i / 2.0);
    printf("%f\n", i / 2 * 1.0);
    return 0;
}

// OUTPUT: -3 3
// OUTPUT: 2 5.000000
// OUTPUT: 4000000000.000000
// OUTPUT: 18000000000000000000.000000
// OUTPUT: -5.000000
// OUTPUT: 3000000000
// OUTPUT: 10000000000000000000
// OUTPUT: -5.000000
// OUTPUT: 250.000000
// OUTPUT: 0.3333333433
// OUTPUT: 0.1000000015
// OUTPUT: 3.500000
// OUTPUT: 3.000000
// EXIT: 0
