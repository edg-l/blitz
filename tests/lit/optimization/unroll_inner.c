// A short innermost loop is unrolled away where that leaves the loop around it flat, and
// the flat loop is then done four elements at a time.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 337 154154816 495248 993
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # count_bits
// CHECK: psrad
// CHECK: pand
// CHECK: paddd
__attribute__((noinline)) int count_bits(int* a, int n) {
    int bits = 0;
    for (int i = 0; i < n; i = i + 1) {
        int w = a[i];
        for (int b = 0; b < 16; b = b + 1) {
            bits = bits + ((w >> b) & 1);
        }
    }
    return bits;
}

// `x[k]` is one element for every lane once `k` is a constant: read once and copied.
// CHECK-LABEL: # product
// CHECK: pshufd
// CHECK: pmuludq
__attribute__((noinline)) int product(int* y) {
    int x[4];
    int d[16];
    for (int k = 0; k < 4; k = k + 1) {
        x[k] = y[k] + 3;
    }
    for (int j = 0; j < 16; j = j + 1) {
        int t = 0;
        for (int k = 0; k < 4; k = k + 1) {
            t = t + x[k] * y[k * 16 + j];
        }
        d[j] = t;
    }
    return d[0] + d[7] * 3 + d[15] * 5;
}

// The fill of a right shift is the sign of the value shifted: none for an unsigned one,
// even though C widens it to a signed `int` first.
// CHECK-LABEL: # halves
// CHECK: psrlw
__attribute__((noinline)) void halves(unsigned short* to, unsigned short* from) {
    for (int i = 0; i < 32; i = i + 1) {
        to[i] = from[i] >> 1;
    }
}

// CHECK-LABEL: # signed_halves
// CHECK: psraw
__attribute__((noinline)) void signed_halves(short* to, short* from) {
    for (int i = 0; i < 32; i = i + 1) {
        to[i] = from[i] >> 1;
    }
}

// The bit shifted in from above is the widened sign's, which a 16-bit lane does not have:
// the shift is done in 32-bit lanes.
// CHECK-LABEL: # wide_shift
// CHECK-NOT: psraw
// CHECK: psrad
// CHECK: packssdw
__attribute__((noinline)) void wide_shift(short* to, short* from) {
    for (int i = 0; i < 32; i = i + 1) {
        to[i] = (unsigned int)from[i] >> 1;
    }
}

// The loop stores into the element it reads every time, so the read cannot be shared.
// CHECK-LABEL: # through
// CHECK-NOT: paddd
// CHECK: ret
__attribute__((noinline)) void through(int* d) {
    for (int i = 0; i < 16; i = i + 1) {
        d[i] = d[5] + i;
    }
}

// CHECK-LABEL: # main
int main(int argc, char** argv) {
    int a[64];
    unsigned short u[32];
    unsigned short v[32];
    short s[32];
    short t[32];
    short w[32];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (i * 2654) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        u[i] = i * 5003;
        s[i] = i * 5003;
    }
    halves(v, u);
    signed_halves(t, s);
    wide_shift(w, s);
    int check = 0;
    for (int i = 0; i < 32; i = i + 1) {
        check = (check * 7 + v[i] + t[i] * 3 + w[i] * 5) & 1048575;
    }
    int bits = count_bits(a, 61);
    int sum = product(a);
    through(a);
    printf("%d %d %d %d\n", bits, sum, check, a[6]);
    return 0;
}
