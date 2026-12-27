// The absolute value functions of the C library are instructions, not calls.
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # whole
// CHECK-NOT: call
// CHECK: neg
// CHECK: cmov
// CHECK-NOT: call
// CHECK-LABEL: # wide
// CHECK-NOT: call
// CHECK: neg
// CHECK-LABEL: # real
// CHECK-NOT: call
// CHECK: ret
// CHECK-LABEL: # single
// CHECK-NOT: call
// CHECK: ret
// OUTPUT: 5 5 0 2147483647 7000000000 7000000000 9
// OUTPUT: 2.5 2.5 0 0 inf 1 nan 1.5 0 12
// OUTPUT: 10
// EXIT: 0

extern int printf(char *fmt, ...);
int abs(int);
long labs(long);
long long llabs(long long);
double fabs(double);
float fabsf(float);

__attribute__((noinline)) int whole(int x) { return abs(x); }
__attribute__((noinline)) long wide(long x) { return labs(x) + llabs(x) - labs(x); }
__attribute__((noinline)) double real(double x) { return fabs(x); }
__attribute__((noinline)) float single(float x) { return fabsf(x); }

// The sign of a zero shows in what divides by it.
__attribute__((noinline)) int is_positive_zero(double x) { return 1.0 / x > 0.0; }

__attribute__((noinline)) int distance(signed char *from, int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) sum += abs(from[i]);
    return sum;
}

int main(void) {
    signed char bytes[4] = {-1, 2, -3, 4};
    double zero = 0.0;
    abs(3);
    printf("%d %d %d %d %ld %ld %d\n", whole(5), whole(-5), whole(0), whole(-2147483647),
           wide(7000000000l), wide(-7000000000l), abs(-9));
    printf("%g %g %g %g %g %d ", real(2.5), real(-2.5), real(0.0), real(-zero), real(-1.0 / zero),
           is_positive_zero(real(-zero)));
    double nan = real(-(zero / zero));
    printf("%s %g %g %g\n", nan != nan ? "nan" : "number", single(-1.5f), single(-0.0f), fabs(-12.0));
    printf("%d\n", distance(bytes, 4));
    return 0;
}
