// Each instruction past the baseline, where the processor is said to have it.
//
// FLAGS: -march=x86-64-v3
// RUN: %tinyc %s -march=x86-64-v3 --emit-asm 2>&1
// CHECK-LABEL: # ones
// CHECK: popcnt
// CHECK-LABEL: # zeros
// CHECK-NOT: xor
// CHECK: lzcnt
// CHECK-LABEL: # without
// CHECK: andn
// CHECK-LABEL: # drop
// CHECK: blsr
// CHECK-LABEL: # lowest
// CHECK: blsi
// CHECK-LABEL: # below
// CHECK: blsmsk
// CHECK-LABEL: # shifts
// CHECK-NOT: cl
// CHECK-DAG: shlx
// CHECK-DAG: shrx
// CHECK-DAG: sarx
// CHECK-LABEL: # turned
// CHECK: rorx

// OUTPUT: 32 64 0 1
// OUTPUT: 0 63 31 7
// OUTPUT: f0f0 fffffffffffffff0
// OUTPUT: 0 8000000000000000 fe
// OUTPUT: 8000000000000000 1 0
// OUTPUT: ffffffffffffffff 1 f
// OUTPUT: 40 fffffffffffffff8 5
// OUTPUT: 254be996bcd2700e

int printf(const char *, ...);
typedef unsigned u32;
typedef unsigned long u64;

__attribute__((noinline)) int ones(u32 a, u64 b) { return __builtin_popcount(a) * 1000 + __builtin_popcountl(b); }
__attribute__((noinline)) int zeros(u64 a) { return __builtin_clzl(a); }
__attribute__((noinline)) u64 without(u64 a, u64 b) { return a & ~b; }
__attribute__((noinline)) u64 drop(u64 a) { return a & (a - 1); }
__attribute__((noinline)) u64 lowest(u64 a) { return a & -a; }
__attribute__((noinline)) u64 below(u64 a) { return a ^ (a - 1); }
__attribute__((noinline)) u64 shifts(u64 a, long b, int n) { return (a << n) + (a >> n) + (u64)(b >> n); }
__attribute__((noinline)) u64 turned(u64 a, u64 b) { return (a << 5 | a >> 59) ^ a ^ b; }

int main(void) {
    int most = ones(~0u, ~0ul), least = ones(0, 1);
    printf("%d %d %d %d\n", most / 1000, most % 1000, least / 1000, least % 1000);
    printf("%d %d %d %d\n", zeros(~0ul), zeros(1), zeros(1ul << 32), zeros(1ul << 56));
    printf("%lx %lx\n", without(0xffff, 0x0f0f), without(~0ul, 15));
    printf("%lx %lx %lx\n", drop(1ul << 63), drop(1ul << 63 | 1), drop(0xff));
    printf("%lx %lx %lx\n", lowest(1ul << 63), lowest(~0ul), lowest(0));
    printf("%lx %lx %lx\n", below(0), below(1), below(8));
    printf("%lx %lx %lx\n", shifts(1, 0, 6), shifts(0, -64, 3), shifts(1, 3, 0));
    printf("%lx\n", turned(0x123456789abcdef, 1));
    return 0;
}
