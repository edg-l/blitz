// RUN: %tinyc %s --emit-asm 2>&1 | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// OUTPUT: abcdef8123456789 d5e6f7c4 468acf13579bdefd 2d82d682468acf12
// EXIT: 0
// The two shifts of a rotate set no bit in common, so `^` and `+` join them as `|` does.

int printf(char *f, ...);

// CHECK-LABEL: # by_xor
// CHECK: rol {{.*}},0x28
// CHECK-NOT: xor
// CHECK: ret
__attribute__((noinline)) unsigned long by_xor(unsigned long x) { return (x >> 24) ^ (x << 40); }

// CHECK-LABEL: # by_add
// CHECK: rol {{.*}},0x7
// CHECK-NOT: add
// CHECK: ret
__attribute__((noinline)) unsigned by_add(unsigned x) { return (x << 7) + (x >> 25); }

// CHECK-LABEL: # two_values
// CHECK: shld
// CHECK: ret
__attribute__((noinline)) unsigned long two_values(unsigned long x, unsigned long y) { return (x << 9) ^ (y >> 55); }

// The counts leave a gap, or an overlap.
// CHECK-LABEL: # not_one
// CHECK-NOT: rol
// CHECK: ret
__attribute__((noinline)) unsigned long not_one(unsigned long x) { return ((x >> 24) ^ (x << 41)) + ((x >> 24) + (x << 39)); }

int main() {
    unsigned long x = 0x8123456789abcdefUL;
    printf("%lx %x %lx %lx\n", by_xor(x), by_add(0x89abcdefu), two_values(x, ~x), not_one(x));
    return 0;
}
