// Integers of 128 bits in every operator, conversion and place an object can be.
//
// tinyc keeps one in two registers: a carry joins the halves of a sum, three products make
// one, and a shift moves bits from one half to the other. Division calls libgcc.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # add
// CHECK: adc
// CHECK-LABEL: # sub
// CHECK: sbb
// OUTPUT: a156fde21aa14dc
// OUTPUT: 5074c48ab9aadcd0
// OUTPUT: 96a77d14200790c7 32 16
// OUTPUT: 6672965aefe4493
// OUTPUT: 654e316b5dd4e672
// OUTPUT: c397d579921753c6
// OUTPUT: wide
// OUTPUT: 5663812cf80b4a7d 1
// EXIT: 0

extern int printf(char* fmt, ...);
typedef __int128 i128; typedef unsigned __int128 u128;
struct S { char c; i128 v; }; struct T { i128 v; };
static i128 table[3] = {-5, (i128)1 << 100, 0x7fffffffffffffffL}; static u128 big = ~(u128)0 / 7;
unsigned long h;
static void mix(u128 v) { h = (h ^ (unsigned long)v) * 0x9e3779b97f4a7c15UL; h = (h ^ (unsigned long)(v >> 64)) * 0x9e3779b97f4a7c15UL; h ^= h >> 29; }
__attribute__((noinline)) i128 add(i128 a, i128 b) { return a + b; }
__attribute__((noinline)) i128 sub(i128 a, i128 b) { return a - b; }
__attribute__((noinline)) u128 mul(u128 a, u128 b) { return a * b; }
__attribute__((noinline)) u128 mulhi(unsigned long a, unsigned long b) { return (u128)a * b; }
__attribute__((noinline)) i128 smul(long a, long b) { return (i128)a * b; }
__attribute__((noinline)) i128 shl(i128 a, int n) { return a << n; }
__attribute__((noinline)) i128 sar(i128 a, int n) { return a >> n; }
__attribute__((noinline)) u128 shr(u128 a, int n) { return a >> n; }
__attribute__((noinline)) i128 divs(i128 a, i128 b) { return a / b; }
__attribute__((noinline)) u128 modu(u128 a, u128 b) { return a % b; }
__attribute__((noinline)) int cmps(i128 a, i128 b) { return (a < b) + 2 * (a <= b) + 4 * (a > b) + 8 * (a >= b) + 16 * (a == b) + 32 * (a != b); }
__attribute__((noinline)) int cmpu(u128 a, u128 b) { int r = 0; if (a < b) r |= 1; if (a >= b && a) r |= 2; if (!a) r |= 4; while (a > b) { r |= 8; a = b; } return r; }
__attribute__((noinline)) i128 stack(int a, long b, int c, int d, int e, i128 f, int g, i128 h, struct T t, int i, i128 j) { return a + b * c + d - e + f * 3 + g + h * 5 + t.v * 7 + i + j * 11; }
__attribute__((noinline)) struct S pack(i128 v, char c) { struct S s; s.c = c; s.v = v; return s; }
__attribute__((noinline)) struct T one(i128 v) { struct T t = {v + 1}; return t; }
__attribute__((noinline)) i128 many(int n, ...) {
    __builtin_va_list ap; __builtin_va_start(ap, n); i128 s = 0;
    for (int i = 0; i < n; i++) { s = s * 3 + __builtin_va_arg(ap, i128); s += __builtin_va_arg(ap, int); }
    __builtin_va_end(ap); return s;
}
__attribute__((noinline)) u128 power(u128 x, unsigned n) { u128 r = 1; while (n) { if (n & 1) r *= x; x *= x; n >>= 1; } return r; }
__attribute__((noinline)) unsigned long mulmod(unsigned long a, unsigned long b, unsigned long m) { return (u128)a * b % m; }
__attribute__((noinline)) void bump(i128 *p, int k) { p[k]++; ++p[k]; p[k] -= 7; p[k] <<= 3; p[k] ^= -1; p[k]--; }
__attribute__((noinline)) i128 choose(int c, i128 a, int b) { return c ? a : b; }
__attribute__((noinline)) i128 jump(i128 a) { i128 s = 0; top: s += a; a = a / 2; if (a) goto top; return s; }
int main(void) {
    long v[] = {0, 1, -1, 5, 0x7fffffffffffffffL, (long)0x8000000000000000UL, 0x123456789abcdefL, -77};
    int n = sizeof v / sizeof *v;
    for (int i = 0; i < n * n; i++) {
        i128 a = ((i128)v[i / n] << 64) | (unsigned long)v[i % n];
        for (int j = 0; j < n * n; j += 3) {
            i128 b = ((i128)v[j / n] << 64) + (unsigned long)v[j % n];
            u128 ua = a, ub = b;
            mix((u128)add((i128)(ua >> 2), (i128)(ub >> 2))); mix(sub((i128)(ua >> 2), (i128)(ub >> 2))); mix(mul(ua, ub)); mix(mulhi(a, b)); mix(smul(a, b));
            mix(sar(a, j * 2)); mix(shr(ua, j * 2)); mix(shl((i128)(ua >> 1 >> (j & 63)), j & 63));
            if (b && b != -1) { mix(divs(a, b)); mix(a % b); } if (ub) { mix(modu(ua, ub)); mix(ua / ub); }
            mix(cmps(a, b)); mix(cmpu(ua, ub)); mix(-(a >> 1)); mix(~a & b); mix(a | b); mix(choose(j & 1, a, j));
        }
        double d = (double)(a >> 3); float f = (float)(u128)a; mix((i128)d); mix((u128)(f / 2)); mix((unsigned long)(d < 0)); mix((i128)(int)a); mix((short)a); mix((i128)(unsigned)a);
        mix(jump(a));
    }
    printf("%lx\n", h);
    mix(stack(1, 2, 3, 4, 5, 6, 7, (i128)1 << 90, one(9), 10, -11)); printf("%lx\n", h);
    struct S s = pack((i128)-3 << 70, 'x'); mix(s.v); mix(s.c); printf("%lx %d %d\n", h, (int)sizeof s, (int)sizeof(i128));
    mix(many(5, (i128)1, 2, (i128)3 << 80, 4, (i128)5, 6, (i128)7, 8, (i128)-9, 10)); printf("%lx\n", h);
    mix(power(3, 77)); mix(mulmod(0xfffffffffffffff1UL, 0xffffffffffffff01UL, 0xffffffffffffffc5UL)); printf("%lx\n", h);
    for (int k = 0; k < 3; k++) { bump(table, k); mix(table[k]); } mix(big); printf("%lx\n", h);
    i128 loc = 12; i128 *p = &loc; *p += (i128)1 << 64; mix(loc); if (loc && !(loc == 12)) printf("%s\n", _Generic(loc, i128: "wide", default: "no")); printf("%lx %d\n", h, v[(i128)3] == 5);
    return 0;
}
