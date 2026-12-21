// Arguments of mixed widths, past the argument registers, and narrowing returns.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
long many(int a, long b, char c, short d, unsigned e, unsigned char f, long g, int h, char i) {
    return a + b + c + d + e + f + g + h + i;
}
double mix(int a, double b, int c, double d, float e, long f, double g, double h, double i, double j, double k) {
    return a + b + c + d + e + f + g + h + i + j + k;
}
int neg(char c, short s) { return c + s; }
unsigned char trunc8(int x) { return x; }
short trunc16(long x) { return x; }
int main() {
    printf("%ld\n", many(1, 2, -3, -4, 5, 250, 7, 8, -9));
    printf("%f\n", mix(1, 2.5, 3, 4.5, 5.5f, 6, 7, 8, 9, 10, 11));
    printf("%d\n", neg(-100, -30000));
    printf("%d\n", trunc8(511));
    printf("%d\n", trunc16(100000));
    printf("%d\n", trunc8(-1) + 1);
    return 0;
}

// OUTPUT: 257
// OUTPUT: 67.500000
// OUTPUT: -30100
// OUTPUT: 255
// OUTPUT: -31072
// OUTPUT: 256
// EXIT: 0
