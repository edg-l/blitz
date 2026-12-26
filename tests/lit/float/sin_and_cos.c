// RUN: %tinyc %s --emit-asm 2>&1 | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// OUTPUT: 0.479426 0.877583 0.932039 0.362358 0.841471 0.540302 0.598475 1.381772
// EXIT: 0
// sin and cos of one angle are one call of sincos. Of two angles, or twice the same function,
// they are not.

double sin(double);
double cos(double);
int printf(const char *format, ...);

// CHECK-LABEL: # both
// CHECK: call
// CHECK-NOT: call
// CHECK: ret
__attribute__((noinline)) void both(double x, double *s, double *c) {
    *c = cos(x);
    *s = sin(x);
}

// CHECK-LABEL: # two_angles
// CHECK: call
// CHECK: call
// CHECK: ret
__attribute__((noinline)) void two_angles(double x, double y, double *s, double *c) {
    *s = sin(x);
    *c = cos(y);
}

// The calls of one angle are around those of the other.
__attribute__((noinline)) double nested(double x, double y) {
    double a = sin(x);
    double b = sin(y);
    double c = cos(y);
    double d = cos(x);
    return a * b + c * d;
}

// CHECK-LABEL: # main

int main() {
    double s, c;
    both(0.5, &s, &c);
    printf("%f %f ", s, c);
    two_angles(1.2, 1.2, &s, &c);
    printf("%f %f ", s, c);
    both(1.0, &s, &c);
    printf("%f %f ", s, c);
    printf("%f %f\n", nested(0.25, 1.1792), sin(0.5) + cos(0.5) + 0.024764);
    return 0;
}
