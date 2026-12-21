// Quotient and remainder of one division used together, under register pressure.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
__attribute__((noinline)) int f(int a, int b, int c, int d, int e, int g) {
    int q1 = a / b; int r1 = a % b;
    int q2 = c / d; int r2 = c % d;
    int q3 = e / g; int r3 = e % g;
    int q4 = (a + c) / (d + 1); int r4 = (a + c) % (d + 1);
    unsigned u1 = (unsigned)a / (unsigned)g; unsigned v1 = (unsigned)a % (unsigned)g;
    long l1 = (long)e * 1000003 / b; long m1 = (long)e * 1000003 % b;
    return q1 * 3 + r1 * 5 + q2 * 7 + r2 * 11 + q3 * 13 + r3 * 17 + q4 * 19 + r4 * 23
         + (int)u1 * 29 + (int)v1 * 31 + (int)l1 + (int)m1 * 37;
}
int main(int argc, char** argv) {
    long acc = 0;
    for (int i = 1; i < 2000; i++) {
        acc += f(i * 7919 - 5000 * argc, i % 13 + 1, -i * 31, i % 7 + 2, i * i, i % 5 + 3);
    }
    printf("%ld\n", acc);
    return 0;
}

// OUTPUT: 34406791367
// EXIT: 0
