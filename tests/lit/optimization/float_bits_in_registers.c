// A union that shows a float as an integer, or the other way round, moves the bits between
// registers: a load of what was stored a moment ago would wait for the store.

// OUTPUT: 3ff8000000000001 2.500000 40100000 3.250000 c0200000
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// CHECK-LABEL: # bits
// CHECK-NOT: [rsp
// CHECK: movq
// CHECK: ret
// CHECK-LABEL: # real
// CHECK-NOT: [rsp
// CHECK: movq
// CHECK: ret
// CHECK-LABEL: # high
// CHECK-NOT: [rsp
// CHECK: movq
// CHECK: shr
// CHECK: ret
// CHECK-LABEL: # half
// CHECK-NOT: [rsp
// CHECK: movd
// CHECK: ret
// CHECK-LABEL: # sign
// CHECK-NOT: movd
// CHECK: 0xc0200000
// CHECK: ret

extern int printf(char* fmt, ...);

typedef union { double d; unsigned long l; unsigned int i[2]; } D;
typedef union { float f; unsigned int i; } F;

__attribute__((noinline)) unsigned long bits(double x) { D u; u.d = x; return u.l + 1ul; }
__attribute__((noinline)) double real(unsigned long x) { D u; u.l = x + 1ul; return u.d; }
__attribute__((noinline)) unsigned int high(double x) { D u; u.d = x; return u.i[1]; }
__attribute__((noinline)) float half(unsigned int x) { F u; u.i = x + 1u; return u.f; }
__attribute__((noinline)) unsigned int sign(void) { F u; u.f = -2.5f; return u.i; }

int main(void) {
    printf("%lx %f %x %f %x\n", bits(1.5), real(0x4003fffffffffffful), high(4.0), (double)half(0x404fffffu), sign());
    return 0;
}
