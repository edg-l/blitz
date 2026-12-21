// Division and remainder of every sign combination and width, truncating toward zero (C17 6.5.5).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    int a = -7;
    int b = 2;
    printf("%d %d\n", a / b, a % b);
    printf("%d %d\n", 7 / -2, 7 % -2);
    printf("%d %d\n", a / -b, a % -b);
    unsigned ua = 4294967289u;
    printf("%u %u\n", ua / 2, ua % 2);
    long la = -9000000000;
    printf("%ld %ld\n", la / 7, la % 7);
    unsigned long ula = 18000000000000000000ul;
    printf("%lu %lu\n", ula / 7, ula % 7);
    int n = -8;
    printf("%d %d %d\n", n / 4, n >> 1, n % 4);
    int m = -9;
    printf("%d %d\n", m / 4, m / 8);
    short s = -100;
    printf("%d %d\n", s / 7, s % 7);
    char c = -100;
    printf("%d %d\n", c / 3, c % 3);
    unsigned char uc = 250;
    printf("%d %d\n", uc / 3, uc % 3);
    return 0;
}

// OUTPUT: -3 -1
// OUTPUT: -3 1
// OUTPUT: 3 -1
// OUTPUT: 2147483644 1
// OUTPUT: -1285714285 -5
// OUTPUT: 2571428571428571428 4
// OUTPUT: -2 -4 0
// OUTPUT: -2 -1
// OUTPUT: -14 -2
// OUTPUT: -33 -1
// OUTPUT: 83 1
// EXIT: 0
