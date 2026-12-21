// 64-bit arithmetic and the widening conversions into it.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    long a = 3000000000;
    long b = a * 3;
    printf("%ld\n", b);
    int i = 2000000000;
    long c = i;
    printf("%ld\n", c * 2);
    long d = (long)i * 2;
    printf("%ld\n", d);
    unsigned u = 4000000000u;
    long e = u;
    printf("%ld\n", e);
    int neg = -5;
    unsigned long f = neg;
    printf("%lu\n", f);
    long g = -1;
    unsigned h = g;
    printf("%u\n", h);
    long m = 0x7fffffffffffffff;
    printf("%ld\n", m);
    long mn = -m - 1;
    printf("%ld\n", mn);
    printf("%ld\n", mn / 3);
    unsigned long um = 0x8000000000000000;
    printf("%lu\n", um >> 63);
    int x = 100000;
    long y = x * 10;
    printf("%ld\n", y);
    short s = 30000;
    int z = s * s;
    printf("%d\n", z);
    printf("%ld\n", sizeof(long) * 3);
    return 0;
}

// OUTPUT: 9000000000
// OUTPUT: 4000000000
// OUTPUT: 4000000000
// OUTPUT: 4000000000
// OUTPUT: 18446744073709551611
// OUTPUT: 4294967295
// OUTPUT: 9223372036854775807
// OUTPUT: -9223372036854775808
// OUTPUT: -3074457345618258602
// OUTPUT: 1
// OUTPUT: 1000000
// OUTPUT: 900000000
// OUTPUT: 24
// EXIT: 0
