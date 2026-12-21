// Six integer values live across a call fit the six callee-saved registers,
// RBP among them when no frame pointer is kept, so none goes through a slot.

// RUN: %tinyc %s --emit-asm 2>&1
// EXIT: 45

extern int printf(char* fmt, ...);

__attribute__((noinline))
int step(int x) {
    return x + 1;
}

// CHECK-LABEL: # six
// CHECK-NOT: {{\[rsp}}
// CHECK: ret
__attribute__((noinline))
int six(int a, int b, int c, int d, int e, int f) {
    int r = step(a);
    return r + a + b * 2 + c * 3 + d - e + f;
}

int main(int argc, char** argv) {
    return six(argc + 4, 3, 5, 7, 2, 8);
}
