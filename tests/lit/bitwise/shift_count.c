// A shift reads the low bits of its count, so what extends or masks the count goes. A mask
// that keeps fewer of those bits stays.
//
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # masked
// CHECK-NOT: and
// CHECK: shl {{.*}},cl
// CHECK-LABEL: # extended
// CHECK-NOT: movsx
// CHECK: sar {{.*}},cl
// CHECK-LABEL: # fewer
// CHECK: and {{.*}},0x1f
// CHECK: shr {{.*}},cl

// OUTPUT: 8000000000000000 2 1
// OUTPUT: -1 -2
// OUTPUT: 100000000 80000000 1
int printf(const char *, ...);
__attribute__((noinline)) unsigned long masked(unsigned long x, int n) { return x << (n & 63); }
__attribute__((noinline)) long extended(long x, char n) { return x >> n; }
__attribute__((noinline)) unsigned long fewer(unsigned long x, int n) { return x >> (n & 31); }
int main(void) {
    printf("%lx %lx %lx\n", masked(1, -1), masked(1, 65), masked(1, 64));
    printf("%ld %ld\n", extended(-5, 63), extended(-5, 2));
    printf("%lx %lx %lx\n", fewer(1ul << 32, 32), fewer(1ul << 32, 33), fewer(1ul << 32, -32 + 32 + 0) >> 32);
    return 0;
}
