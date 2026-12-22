// A constant is not hoisted out of a loop. The self tail calls of `nest` are a loop with
// a call in it, and a register holding the 1 across that call would be a callee-saved
// one, with its push and pop on every invocation.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # nest
// CHECK: call
// CHECK: mov    {{[a-z0-9]+}},0x1
// CHECK: ret

extern int printf(char* fmt, ...);

__attribute__((noinline)) int nest(int m, int n) {
    if (m == 0) {
        return n + 1;
    }
    if (n == 0) {
        return nest(m - 1, 1);
    }
    return nest(m - 1, nest(m, n - 1));
}

int main(int argc, char** argv) {
    printf("%d\n", nest(2, argc + 5));
    return 0;
}

// OUTPUT: 15
// EXIT: 0
