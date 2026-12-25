// Bit operations and arithmetic that says whether it overflowed, over the values at the edges
// of every width, each written as a function so that nothing is folded away.

// OUTPUT: 4926e20ecec37feb
// EXIT: 0

// A rotate written with two shifts is one, and a check of an addition is the flag it leaves.
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # rol
// CHECK: rol
// CHECK-LABEL: # ror13
// CHECK-NOT: shr
// CHECK: ret
// CHECK-LABEL: # sadd
// CHECK-NOT: cmp
// CHECK: cmovo
// The product is also made without a multiply, and the flag needs one.
// CHECK-LABEL: # smul7
// CHECK: imul
// CHECK-NEXT: cmovo
// CHECK-LABEL: # usub
// CHECK-NOT: cmp
// CHECK: jb

int printf(const char *, ...);
__attribute__((noinline)) unsigned rol(unsigned x, int k) { return x << (k & 31) | x >> (-k & 31); }
__attribute__((noinline)) unsigned long ror13(unsigned long x) { return x >> 13 | x << 51; }
__attribute__((noinline)) unsigned short sw16(unsigned short x) { return __builtin_bswap16(x); }
__attribute__((noinline)) int pop(unsigned x) { return __builtin_popcount(x); }
__attribute__((noinline)) int popl(unsigned long x) { return __builtin_popcountl(x) + __builtin_popcountll(~x); }
__attribute__((noinline)) int sadd(int a, int b, int *r) { return __builtin_add_overflow(a, b, r); }
__attribute__((noinline)) int umul(unsigned long a, unsigned long b, unsigned long *r) { return __builtin_mul_overflow(a, b, r); }
__attribute__((noinline)) int smul7(long a, long *r) { return __builtin_mul_overflow(a, 7L, r); }
__attribute__((noinline)) int smul3(int a, int *r) { return __builtin_mul_overflow(a, 3, r); }
__attribute__((noinline)) int usub(unsigned a, unsigned b, unsigned *r) { if (__builtin_sub_overflow(a, b, r)) return 10; return 20; }
__attribute__((noinline)) int mixed(long a, unsigned long b, int *r) { return __builtin_mul_overflow(a, b, r); }
__attribute__((noinline)) int mixl(long a, unsigned long b, long *r) { return __builtin_mul_overflow(a, b, r); }
__attribute__((noinline)) int uu_s(unsigned a, unsigned b, int *r) { return __builtin_sub_overflow(a, b, r); }
__attribute__((noinline)) int ss_u(int a, int b, unsigned *r) { return __builtin_add_overflow(a, b, r); }
__attribute__((noinline)) int c8(signed char a, signed char b, signed char *r) { return __builtin_mul_overflow(a, b, r); }
__attribute__((noinline)) int s16(short a, short b, short *r) { return __builtin_add_overflow(a, b, r); }
__attribute__((noinline)) int likely(long a, long b) { if (__builtin_expect(a < b && b != 3, 1)) return 5; return 6; }
int main(void) {
    long v[] = {0, 1, -1, 2, 7, 0x7fffffff, 0x80000000L, -0x80000000L, 0xffffffffL, 0x7fffffffffffffffL, (long)0x8000000000000000UL, 0x123456789abcdef0L, 127, 128, 32767, 46341, 0x100000000L, -3};
    int n = sizeof v / sizeof *v; unsigned long h = 0;
    for (int i = 0; i < n; i++) {
        long a = v[i]; int r1 = 0;
        unsigned long bits[] = {rol(a, i), ror13(a), sw16(a), pop(a), popl(a), __builtin_parity(a),
                                __builtin_ffsl(a) + __builtin_ffs(a), __builtin_bswap32(a), __builtin_bswap64(a)};
        for (int k = 0; k < 9; k++) h = h * 31 + bits[k];
        for (int j = 0; j < n; j++) {
            long b = v[j]; int r = 0, r2 = 0, r5, r8; unsigned long ur; long lr, ml, l2; unsigned u, u2; signed char c; short s; int r7;
            int f[] = {sadd(a, b, &r), umul(a, b, &ur), smul7(a, &lr), smul3(a, &r2), usub(a, b, &u), mixed(a, b, &r5), mixl(a, b, &ml), uu_s(a, b, &r7), ss_u(a, b, &u2), c8(a, b, &c), s16(a, b, &s), likely(a, b), __builtin_ssubl_overflow(a, b, &l2) };
            for (int k = 0; k < 13; k++) h = h * 31 + f[k];
            h = h * 31 + r + ur + lr + l2 + r2 + u + r5 + ml + r7 + u2 + c + s;
        }
    }
    printf("%lx\n", h);
    return 0;
}
