// The smaller and the larger of two integers, lane by lane, and 32-bit products: one
// instruction each where the processor has SSE4.1.
//
// FLAGS: -march=x86-64-v2
// RUN: %tinyc %s -march=x86-64-v2 --emit-asm 2>&1
// CHECK-LABEL: # smin
// CHECK: pminsd
// CHECK-LABEL: # smax
// CHECK: pmaxsd
// CHECK-LABEL: # umin
// CHECK: pminud
// CHECK-LABEL: # umax
// CHECK: pmaxud
// CHECK-LABEL: # ucap
// CHECK: pminud
// CHECK-LABEL: # mul
// CHECK: pmulld
// CHECK-LABEL: # wmax
// CHECK: pmaxsw
// CHECK-LABEL: # bmin
// CHECK: pminub
// CHECK-LABEL: # top
// CHECK: pmaxsd

// OUTPUT: -5904523237583114416
// OUTPUT: -6835336078483368179
// OUTPUT: -2582983884489753560
// OUTPUT: -908226125063429289
// OUTPUT: -5429102916735688923
// OUTPUT: -8820669684352929915
// OUTPUT: 7245973951885276923
// OUTPUT: -6342307471643524575
// OUTPUT: -8845863792171075562
// OUTPUT: 2030201366

int printf(const char *, ...);
int a[37], b[37], c[37];
unsigned ua[37], ub[37], uc[37];
short sa[37], sb[37], sc[37];
unsigned char ca[37], cb[37], cc[37];
__attribute__((noinline)) void smin(int n) { for (int i = 0; i < n; i++) c[i] = a[i] < b[i] ? a[i] : b[i]; }
__attribute__((noinline)) void smax(int n) { for (int i = 0; i < n; i++) c[i] = a[i] > b[i] ? a[i] : b[i]; }
__attribute__((noinline)) void umin(int n) { for (int i = 0; i < n; i++) uc[i] = ua[i] < ub[i] ? ua[i] : ub[i]; }
__attribute__((noinline)) void umax(int n) { for (int i = 0; i < n; i++) uc[i] = ua[i] > ub[i] ? ua[i] : ub[i]; }
__attribute__((noinline)) void ucap(int n) { for (int i = 0; i < n; i++) uc[i] = ua[i] > 3000000000u ? 3000000000u : ua[i]; }
__attribute__((noinline)) void clamp(int n) { for (int i = 0; i < n; i++) { int v = a[i]; if (v < -500) v = -500; if (v > 900) v = 900; c[i] = v; } }
__attribute__((noinline)) void mul(int n) { for (int i = 0; i < n; i++) c[i] = a[i] * b[i]; }
__attribute__((noinline)) void wmax(int n) { for (int i = 0; i < n; i++) sc[i] = sa[i] > sb[i] ? sa[i] : sb[i]; }
__attribute__((noinline)) void bmin(int n) { for (int i = 0; i < n; i++) cc[i] = ca[i] < cb[i] ? ca[i] : cb[i]; }
__attribute__((noinline)) int top(int n) { int m = a[0]; for (int i = 1; i < n; i++) if (a[i] > m) m = a[i]; return m; }
long sum(void) { long s = 0; for (int i = 0; i < 37; i++) s = s * 31 + c[i] + uc[i] + sc[i] + cc[i]; return s; }
int main(void) {
    unsigned x = 12345;
    for (int i = 0; i < 37; i++) {
        x = x * 1103515245u + 12345u; a[i] = (int)x >> (i % 3 * 10); ua[i] = x;
        x = x * 1103515245u + 12345u; b[i] = (int)x >> (i % 3 * 10); ub[i] = x;
        sa[i] = a[i]; sb[i] = b[i]; ca[i] = a[i] >> 3; cb[i] = b[i] >> 3;
    }
    smin(37); printf("%ld\n", sum()); smax(37); printf("%ld\n", sum());
    umin(37); printf("%ld\n", sum()); umax(37); printf("%ld\n", sum()); ucap(37); printf("%ld\n", sum());
    clamp(37); printf("%ld\n", sum()); mul(37); printf("%ld\n", sum());
    wmax(37); printf("%ld\n", sum()); bmin(37); printf("%ld\n", sum()); printf("%d\n", top(37));
    return 0;
}
