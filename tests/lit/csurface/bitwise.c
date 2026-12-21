// Bitwise operators across widths and signedness.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int popcount(unsigned v) { int c = 0; while (v) { c += v & 1; v >>= 1; } return c; }
int main() {
    unsigned a = 0xF0F0F0F0u;
    unsigned b = 0x0FF00FF0u;
    printf("%x %x %x %x\n", a & b, a | b, a ^ b, ~a);
    printf("%d\n", popcount(a));
    int n = -1;
    printf("%x\n", n);
    printf("%d\n", n & 0xff);
    long l = -256;
    printf("%lx\n", l);
    printf("%ld\n", l & 0xffff);
    char c = -1;
    unsigned char uc = c;
    printf("%d %d\n", c & 0x0f, uc);
    int m = 0x12345678;
    printf("%x\n", (m >> 16) & 0xff);
    printf("%x\n", ((unsigned)m << 4) | (m >> 28));
    unsigned rot = (unsigned)m;
    printf("%x\n", (rot << 8) | (rot >> 24));
    printf("%d\n", !!m);
    printf("%d\n", ~0 == -1);
    return 0;
}

// OUTPUT: f000f0 fff0fff0 ff00ff00 f0f0f0f
// OUTPUT: 16
// OUTPUT: ffffffff
// OUTPUT: 255
// OUTPUT: ffffffffffffff00
// OUTPUT: 65280
// OUTPUT: 15 255
// OUTPUT: 34
// OUTPUT: 23456781
// OUTPUT: 34567812
// OUTPUT: 1
// OUTPUT: 1
// EXIT: 0
