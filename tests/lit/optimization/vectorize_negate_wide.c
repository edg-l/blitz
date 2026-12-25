// A product of 64-bit lanes and -1, whose bits are all set, is a subtraction from zero.
//
// The rule that writes a product as shifts and additions counted the set bits by adding one
// to the constant, which overflows for this one.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # negate
// CHECK: psubq
// CHECK-NOT: psllq
// OUTPUT: 105024 4294952992
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) unsigned long negate(unsigned long* a, int n) {
    unsigned long seen = 0ul;
    for (int i = 0; i < n; i = i + 1) {
        seen = seen ^ (a[i] * 18446744073709551615ul);
    }
    return seen;
}

__attribute__((noinline)) unsigned int narrow(unsigned int* a, int n) {
    unsigned int seen = 0u;
    for (int i = 0; i < n; i = i + 1) {
        seen = seen + (a[i] * 4294967295u);
    }
    return seen;
}

int main() {
    unsigned long a[64];
    unsigned int b[64];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (unsigned long)(i * 1049 + 80);
        b[i] = (unsigned int)(i * 7 + 3);
    }
    printf("%lu %u\n", negate(a, 64), narrow(b, 64));
    return 0;
}
