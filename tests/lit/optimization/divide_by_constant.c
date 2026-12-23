// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// No division by a constant is left, and both results of one divisor share a quotient.
//
// CHECK-LABEL: # signed_7
// CHECK-NOT: div
// CHECK-LABEL: # signed_rem_11
// CHECK-NOT: div
// CHECK-LABEL: # signed_8
// CHECK-NOT: div
// CHECK-LABEL: # signed_rem_8
// CHECK-NOT: div
// CHECK-LABEL: # unsigned_7
// CHECK-NOT: div
// CHECK-LABEL: # unsigned_rem_10
// CHECK-NOT: div
// CHECK-LABEL: # long_10
// CHECK-NOT: div
// CHECK-LABEL: # long_neg_7
// CHECK-NOT: div
// CHECK-LABEL: # ulong_7
// CHECK-NOT: div
// CHECK-LABEL: # ulong_big
// CHECK-NOT: div
// CHECK-LABEL: # short_100
// CHECK-NOT: div
// CHECK-LABEL: # both
// CHECK-NOT: div
// CHECK: imul
// CHECK-LABEL: # by_variable
// CHECK: idiv
// CHECK-LABEL: # main
// OUTPUT: 306783378 -306783378 -1 7
// OUTPUT: 1 -2 -7 0
// OUTPUT: 268435455 -268435456 0 6
// OUTPUT: 7 0 -7 7
// OUTPUT: 613566756 613566755 0
// OUTPUT: 5 9 6
// OUTPUT: 922337203685477580 -922337203685477580 -7
// OUTPUT: -1317624576693539401 1317624576693539401 10
// OUTPUT: 2635249153387078802 2635249153387078802 1976436865040309102
// OUTPUT: 1 1 0
// OUTPUT: -327 1
// OUTPUT: 3707 -644245100 -14
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int signed_7(int x) { return x / 7; }
__attribute__((noinline)) int signed_rem_11(int x) { return x % 11; }
__attribute__((noinline)) int signed_8(int x) { return x / 8; }
__attribute__((noinline)) int signed_rem_8(int x) { return x % 8; }
__attribute__((noinline)) unsigned int unsigned_7(unsigned int x) { return x / 7u; }
__attribute__((noinline)) unsigned int unsigned_rem_10(unsigned int x) { return x % 10u; }
__attribute__((noinline)) long long_10(long x) { return x / 10l; }
__attribute__((noinline)) long long_neg_7(long x) { return x / (-7l); }
__attribute__((noinline)) unsigned long ulong_7(unsigned long x) { return x / 7ul; }
__attribute__((noinline)) unsigned long ulong_big(unsigned long x) { return x / 13835058055282163715ul; }
__attribute__((noinline)) short short_100(short x) { return (short)(x / 100); }
__attribute__((noinline)) int both(int x) { return x / 10 * 3 + x % 10; }
__attribute__((noinline)) int by_variable(int x, int d) { return x / d; }

int main(void) {
    int edge = 2147483647;
    int least = -edge - 1;
    unsigned long top = 18446744073709551615ul;
    printf("%d %d %d %d\n", signed_7(edge), signed_7(least), signed_7(-7), signed_7(55));
    printf("%d %d %d %d\n", signed_rem_11(edge), signed_rem_11(least), signed_rem_11(-7), signed_rem_11(55));
    printf("%d %d %d %d\n", signed_8(edge), signed_8(least), signed_8(-7), signed_8(55));
    printf("%d %d %d %d\n", signed_rem_8(edge), signed_rem_8(least), signed_rem_8(-7), signed_rem_8(55));
    printf("%u %u %u\n", unsigned_7(4294967295u), unsigned_7(4294967289u), unsigned_7(6u));
    printf("%u %u %u\n", unsigned_rem_10(4294967295u), unsigned_rem_10(4294967289u), unsigned_rem_10(6u));
    printf("%ld %ld %ld\n", long_10((long)(top / 2ul)), long_10(-(long)(top / 2ul) - 1l), long_10(-70l));
    printf("%ld %ld %ld\n", long_neg_7((long)(top / 2ul)), long_neg_7(-(long)(top / 2ul) - 1l), long_neg_7(-70l));
    printf("%lu %lu %lu\n", ulong_7(top), ulong_7(top - 1ul), ulong_7(13835058055282163714ul));
    printf("%lu %lu %lu\n", ulong_big(top), ulong_big(top - 1ul), ulong_big(13835058055282163714ul));
    printf("%d %d\n", (int)short_100((short)-32768), (int)short_100((short)199));
    printf("%d %d %d\n", both(12345), both(least), by_variable(-100, 7));
    return 0;
}
