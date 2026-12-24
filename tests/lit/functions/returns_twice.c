// A function that calls `setjmp` keeps its frame for the second return: it ends with a call and
// no jump, and it is not inlined. Its caller gives up its own frame as any function does.
// CHECK-LABEL: # guarded
// CHECK: call
// CHECK-NOT: jmp
// CHECK: call
// CHECK-LABEL: # outer
// CHECK-NOT: call
// CHECK: jmp
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// OUTPUT: 22 -1 42 -1 62 -1
//
// EXIT: 0
extern int printf(const char *f, ...);
extern int _setjmp(long *state) __attribute__((returns_twice));
extern void longjmp(long *state, int value) __attribute__((noreturn));

long state[25];

__attribute__((noinline)) int deeper(int depth, int a, int b) {
    if (depth > 0) return deeper(depth - 1, b, a + 1) + a;
    if (a > b) longjmp(state, a);
    return -1 - a + a;
}

static int guarded(int a, int b) {
    int kept = a * 10 + b;
    if (_setjmp(state) == 0) return deeper(0, a, b);
    return kept + b;
}

__attribute__((noinline)) int outer(int a, int b) { return guarded(a + 1, b); }

int main(int argc, char **argv) {
    for (int i = 0; i < 3; i++) printf("%d %d%c", outer(argc + 2 * i, argc), outer(argc, argc + 5), i < 2 ? ' ' : '\n');
    return 0;
}
