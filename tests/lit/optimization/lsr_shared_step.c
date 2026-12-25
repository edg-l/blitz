// Arrays walked in step share one stepping pointer: the others are a fixed distance from
// it, which the addressing mode adds. The pointer's own next value is read through its
// encoding too (`[p+0x10]`), so stepping it takes one instruction and no copy.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # spread
// CHECK: movdqu {{xmm[0-9]+}},XMMWORD PTR [{{[a-z0-9]+}}+0x10]
// CHECK: movdqu {{xmm[0-9]+}},XMMWORD PTR [{{[a-z0-9]+}}+{{[a-z0-9]+}}*{{[18]}}
// CHECK: movdqu {{xmm[0-9]+}},XMMWORD PTR [{{[a-z0-9]+}}+{{[a-z0-9]+}}*{{[18]}}
// CHECK: movdqu XMMWORD PTR [{{[a-z0-9]+}}+{{[a-z0-9]+}}*1
// CHECK: movdqu XMMWORD PTR
// CHECK-NEXT: add
// CHECK-NEXT: lea
// CHECK-NEXT: cmp
// CHECK-NEXT: jl
// OUTPUT: 7974.034217 1002319774
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void spread(double* to, double* from, int w, int row) {
    for (int x = 1; x < w - 1; x++) {
        int at = row * w + x;
        to[at] = 0.25 * (from[at - 1] + from[at + 1] + from[at - w] + from[at + w]);
    }
}

__attribute__((noinline)) int mixed(int* a, short* b, int* c, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) {
        s += a[i * 3] ^ (int)b[i * 6 + 1];
        c[i * 3 + 2] = s;
    }
    return s;
}

int main(void) {
    double from[77];
    double to[77];
    for (int i = 0; i < 77; i++) {
        from[i] = (double)((i * 37) % 101);
        to[i] = 0.0;
    }
    double sum = 0.0;
    for (int w = 3; w < 12; w++) {
        spread(to, from, w, 1);
        spread(from, to, w, 2);
    }
    for (int i = 0; i < 77; i++) {
        sum += to[i] * (double)(i + 1) + from[i];
    }
    int a[40];
    short b[80];
    int c[40];
    for (int i = 0; i < 40; i++) {
        a[i] = i * i - 90;
        c[i] = i;
    }
    for (int i = 0; i < 80; i++) {
        b[i] = (short)(i * 1000);
    }
    int m = mixed(a, b, c, 12);
    m = m * 31 + mixed(c, b, a, 11);
    for (int i = 0; i < 40; i++) {
        m = m * 7 + a[i] - c[i];
    }
    printf("%.6f %d\n", sum, m);
    return 0;
}
