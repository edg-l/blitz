// Conversions at a call and at a return, and float-heavy signatures.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int take_int(int x) { return x; }
long take_long(long x) { return x; }
char take_char(char c) { return c; }
unsigned short take_us(unsigned short v) { return v; }
double take_d(double d) { return d; }
float take_f(float f) { return f * 2; }
int ret_trunc(void) { long v = 0x1234567890; return v; }
double ret_conv(void) { int i = 7; return i; }
unsigned ret_u(void) { return -1; }
char ret_c(void) { return 300; }
float many_f(float a, float b, float c, float d, float e, float f, float g, float h, float i, float j) {
    return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8 + i * 9 + j * 10;
}
double mixed(float a, double b, int c, float d) { return a + b + c + d; }
int main(int argc, char** argv) {
    long big = 0x100000005;
    printf("%d\n", take_int(big));
    printf("%ld\n", take_long(-argc));
    printf("%d\n", take_char(511));
    printf("%d\n", take_us(-1));
    printf("%f\n", take_d(argc));
    printf("%f\n", take_f(1.25));
    printf("%d %f %u %d\n", ret_trunc(), ret_conv(), ret_u(), ret_c());
    printf("%f\n", many_f(1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    float fa = 0.5f;
    printf("%f\n", mixed(fa, 0.25, argc, fa));
    printf("%f %f\n", fa, fa * 3);
    return 0;
}

// OUTPUT: 5
// OUTPUT: -1
// OUTPUT: -1
// OUTPUT: 65535
// OUTPUT: 1.000000
// OUTPUT: 2.500000
// OUTPUT: 878082192 7.000000 4294967295 44
// OUTPUT: 385.000000
// OUTPUT: 2.250000
// OUTPUT: 0.500000 1.500000
// EXIT: 0
