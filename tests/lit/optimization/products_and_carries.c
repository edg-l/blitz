// A product of numbers of eight digits, with its carries. The multiplier starts one multiplication per
// cycle, so the carries of the first digits go between the products of the later ones and not
// behind them all: there are multiplications behind the first shift that carries.

// OUTPUT: 18350751944164678530
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// CHECK-LABEL: # product
// CHECK: shr    {{[a-z0-9]+}},0x19
// CHECK: imul
// CHECK: imul
// CHECK: imul
// CHECK: imul
// CHECK: imul
// CHECK: ret
// CHECK-LABEL: # main

extern int printf(char* fmt, ...);

__attribute__((noinline)) void product(unsigned long* h, unsigned long* a, unsigned long* b) {
    unsigned long a0 = a[0]; unsigned long a1 = a[1]; unsigned long a2 = a[2]; unsigned long a3 = a[3]; unsigned long a4 = a[4]; unsigned long a5 = a[5]; unsigned long a6 = a[6]; unsigned long a7 = a[7];
    unsigned long b0 = b[0]; unsigned long b1 = b[1]; unsigned long b2 = b[2]; unsigned long b3 = b[3]; unsigned long b4 = b[4]; unsigned long b5 = b[5]; unsigned long b6 = b[6]; unsigned long b7 = b[7];
    unsigned long c1 = b1 * 19ul; unsigned long c2 = b2 * 19ul; unsigned long c3 = b3 * 19ul; unsigned long c4 = b4 * 19ul; unsigned long c5 = b5 * 19ul; unsigned long c6 = b6 * 19ul; unsigned long c7 = b7 * 19ul;
    unsigned long d1 = a1 * 2ul; unsigned long d3 = a3 * 2ul; unsigned long d5 = a5 * 2ul; unsigned long d7 = a7 * 2ul;
    unsigned long t0 = a0 * b0 + d1 * c7 + a2 * c6 + d3 * c5 + a4 * c4 + d5 * c3 + a6 * c2 + d7 * c1;
    unsigned long t1 = a0 * b1 + a1 * b0 + a2 * c7 + a3 * c6 + a4 * c5 + a5 * c4 + a6 * c3 + a7 * c2;
    unsigned long t2 = a0 * b2 + d1 * b1 + a2 * b0 + d3 * c7 + a4 * c6 + d5 * c5 + a6 * c4 + d7 * c3;
    unsigned long t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * c7 + a5 * c6 + a6 * c5 + a7 * c4;
    unsigned long t4 = a0 * b4 + d1 * b3 + a2 * b2 + d3 * b1 + a4 * b0 + d5 * c7 + a6 * c6 + d7 * c5;
    unsigned long t5 = a0 * b5 + a1 * b4 + a2 * b3 + a3 * b2 + a4 * b1 + a5 * b0 + a6 * c7 + a7 * c6;
    unsigned long t6 = a0 * b6 + d1 * b5 + a2 * b4 + d3 * b3 + a4 * b2 + d5 * b1 + a6 * b0 + d7 * c7;
    unsigned long t7 = a0 * b7 + a1 * b6 + a2 * b5 + a3 * b4 + a4 * b3 + a5 * b2 + a6 * b1 + a7 * b0;
    unsigned long c;
    c = (t0 + (1ul << 24)) >> 25; t0 = t0 - (c << 25); t1 = t1 + c;
    c = (t4 + (1ul << 24)) >> 25; t4 = t4 - (c << 25); t5 = t5 + c;
    c = (t1 + (1ul << 24)) >> 25; t1 = t1 - (c << 25); t2 = t2 + c;
    c = (t5 + (1ul << 24)) >> 25; t5 = t5 - (c << 25); t6 = t6 + c;
    c = (t2 + (1ul << 24)) >> 25; t2 = t2 - (c << 25); t3 = t3 + c;
    c = (t6 + (1ul << 24)) >> 25; t6 = t6 - (c << 25); t7 = t7 + c;
    c = (t3 + (1ul << 24)) >> 25; t3 = t3 - (c << 25); t4 = t4 + c;
    c = (t7 + (1ul << 24)) >> 25; t7 = t7 - (c << 25); t0 = t0 + c * 19ul;
    c = (t4 + (1ul << 24)) >> 25; t4 = t4 - (c << 25); t5 = t5 + c;
    c = (t7 + (1ul << 24)) >> 25; t7 = t7 - (c << 25); t0 = t0 + c * 19ul;
    c = (t0 + (1ul << 24)) >> 25; t0 = t0 - (c << 25); t1 = t1 + c;
    h[0] = t0; h[1] = t1; h[2] = t2; h[3] = t3; h[4] = t4; h[5] = t5; h[6] = t6; h[7] = t7;
}

int main(void) {
    unsigned long a[8]; unsigned long b[8]; unsigned long h[8];
    for (int i = 0; i < 8; i++) { a[i] = 30000000ul + i * 777ul; b[i] = 29000000ul - i * 991ul; }
    for (int i = 0; i < 50; i++) { product(h, a, b); for (int k = 0; k < 8; k++) { a[k] = h[k]; } }
    unsigned long sum = 0;
    for (int k = 0; k < 8; k++) { sum = sum * 31ul + h[k]; }
    printf("%lu\n", sum);
    return 0;
}
