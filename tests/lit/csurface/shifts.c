// Shifts of every width and signedness by constants (C17 6.5.7).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    int a = -16;
    printf("%d %d\n", a >> 2, (int)((unsigned)a << 2));
    unsigned ua = 0x80000000u;
    printf("%u %u\n", ua >> 31, ua >> 4);
    long la = -1;
    printf("%ld\n", la >> 40);
    unsigned long ula = 0xffffffffffffffff;
    printf("%lu\n", ula >> 40);
    char c = -128;
    printf("%d\n", c >> 3);
    unsigned char uc = 128;
    printf("%d\n", uc >> 3);
    printf("%d\n", uc << 3);
    short s = -32768;
    printf("%d\n", s >> 4);
    int k = 5;
    printf("%d %d\n", 1 << k, -1 >> k);
    long one = 1;
    printf("%ld\n", one << 40);
    unsigned v = 1u << 31 >> 31;
    printf("%u\n", v);
    return 0;
}

// OUTPUT: -4 -64
// OUTPUT: 1 134217728
// OUTPUT: -1
// OUTPUT: 16777215
// OUTPUT: -16
// OUTPUT: 16
// OUTPUT: 1024
// OUTPUT: -2048
// OUTPUT: 32 -1
// OUTPUT: 1099511627776
// OUTPUT: 1
// EXIT: 0
