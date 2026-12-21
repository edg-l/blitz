// Chains of casts between integer widths and pointers.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    long big = 0x123456789;
    printf("%d\n", (int)big);
    printf("%d\n", (short)big);
    printf("%d\n", (char)big);
    printf("%d\n", (unsigned char)big);
    int n = -1;
    printf("%lu\n", (unsigned long)n);
    printf("%lu\n", (unsigned long)(unsigned)n);
    printf("%ld\n", (long)(unsigned char)n);
    printf("%ld\n", (long)(short)65535);
    unsigned short us = 65535;
    printf("%d\n", (short)us);
    printf("%d\n", (int)(char)(unsigned char)200);
    double d = 255.9;
    printf("%d\n", (unsigned char)(int)d);
    long l = -1;
    printf("%d\n", (unsigned)l == 4294967295u);
    int* p = (int*)0;
    printf("%d\n", p == 0);
    long addr = (long)p;
    printf("%ld\n", addr);
    return 0;
}

// OUTPUT: 591751049
// OUTPUT: 26505
// OUTPUT: -119
// OUTPUT: 137
// OUTPUT: 18446744073709551615
// OUTPUT: 4294967295
// OUTPUT: 255
// OUTPUT: -1
// OUTPUT: -1
// OUTPUT: -56
// OUTPUT: 255
// OUTPUT: 1
// OUTPUT: 1
// OUTPUT: 0
// EXIT: 0
