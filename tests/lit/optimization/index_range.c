// A counting loop's index is never negative, so the sign extension every
// subscript pays becomes a zero extension: `mov r32, r32`, which the renamer
// can eliminate, where `movsxd` is an ALU op.
//
// `up` is the shape the proof takes: start at a constant >= 0, step by 1, stay
// in the loop while `i < n`. The other three must keep their `movsxd`, each for
// the condition it breaks: a negative start, a `<=` against a bound that could
// be the type's maximum (so `i + 1` could wrap), and a step down.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 45 28 36 15
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline))
int up(int* a, int n) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        s = s + a[i];
    }
    return s;
}

__attribute__((noinline))
int from_neg(int* a, int n) {
    int s = 0;
    for (int i = -3; i < n; i = i + 1) {
        s = s + a[i + 3];
    }
    return s;
}

__attribute__((noinline))
int le_var(int* a, int n) {
    int s = 0;
    for (int i = 0; i <= n; i = i + 1) {
        s = s + a[i];
    }
    return s;
}

__attribute__((noinline))
int down(int* a, int n) {
    int s = 0;
    for (int i = n - 1; i >= 0; i = i - 1) {
        s = s + a[i];
    }
    return s;
}

int main(int argc, char** argv) {
    int a[16];
    for (int i = 0; i < 16; i = i + 1) {
        a[i] = i * argc;
    }
    printf("%d %d %d %d\n", up(a, 10), from_neg(a, 5), le_var(a, 8), down(a, 6));
    return 0;
}

// CHECK-LABEL: # up
// CHECK-NOT: movsxd
// CHECK-LABEL: # from_neg
// CHECK: movsxd
// CHECK-LABEL: # le_var
// CHECK: movsxd
// CHECK-LABEL: # down
// CHECK: movsxd
// CHECK-LABEL: # main
