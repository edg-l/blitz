// The address is out of the way of the arguments, a call at the end is a jump, and a callee
// that is known after all is called by its name or inlined.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// OUTPUT: 8 1 -2
// OUTPUT: 9
// OUTPUT: 8
//
// EXIT: 0

extern int printf(const char *format, ...);

// CHECK-LABEL: # pass_on
// CHECK-NOT: call
// CHECK: jmp    {{[a-z0-9]+}}
__attribute__((noinline)) int pass_on(int (*f)(int, int), int a, int b) { return f(a, b); }

// CHECK-LABEL: # keep_going
// CHECK: call   {{r[a-z0-9]+}}
// CHECK: ret
__attribute__((noinline)) int keep_going(int (*f)(int, int), int a, int b) { return f(b, a) + a; }

// The address outlives a call, in a register that the epilogue restores before the jump.
// CHECK-LABEL: # after_another
// CHECK: jmp    {{[a-z0-9]+}}
__attribute__((noinline)) int after_another(int (*f)(int, int), int a, int b) {
    printf("%d\n", a);
    return f(a, b);
}

static int minus(int a, int b) { return a - b; }

// CHECK-LABEL: # known
// CHECK-NOT: call
// CHECK-NOT: jmp
// CHECK: ret
__attribute__((noinline)) int known(int a) {
    int (*f)(int, int) = minus;
    return f(a, 3);
}

int main(int argc, char **argv) {
    printf("%d %d %d\n", pass_on(minus, 9, argc), keep_going(minus, 9, argc), known(argc));
    printf("%d\n", after_another(minus, 9, argc));
    return 0;
}
