// Comparisons between signed and unsigned operands of every width (C17 6.3.1.8).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    unsigned u = 1;
    int i = -1;
    printf("%d\n", i < u);
    printf("%d\n", u > i);
    long l = -1;
    printf("%d\n", l < u);
    unsigned long ul = 1;
    printf("%d\n", l < ul);
    unsigned short us = 1;
    printf("%d\n", i < us);
    unsigned char uc = 0;
    printf("%d\n", uc - 1 < 0);
    printf("%d\n", u - 2 > 0);
    printf("%u\n", u - 2);
    printf("%lu\n", ul - 2);
    unsigned x = 3000000000u;
    printf("%u %d\n", x, (int)x);
    printf("%d\n", x > 2000000000);
    printf("%d\n", (int)x < 0);
    return 0;
}

// OUTPUT: 0
// OUTPUT: 0
// OUTPUT: 1
// OUTPUT: 0
// OUTPUT: 1
// OUTPUT: 1
// OUTPUT: 1
// OUTPUT: 4294967295
// OUTPUT: 18446744073709551615
// OUTPUT: 3000000000 -1294967296
// OUTPUT: 1
// OUTPUT: 1
// EXIT: 0
