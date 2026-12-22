// PASSES: -closed-form
// EXIT: 10
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// counting down from 10 to 0, the decrement a negative lea displacement --
// the constant is in the instruction rather than a register of its own
// CHECK: mov    {{[a-z0-9]+}},0xa
// CHECK: dec    {{[a-z0-9]+}}
// The header's test is copied onto the back edge, so the loop closes on the
// conditional and no unconditional jump closes it.
// CHECK: test   {{[a-z0-9]+}},{{[a-z0-9]+}}
// CHECK: jg
// CHECK-NOT: jmp

int main() {
    int sum = 0;
    for (int i = 10; i > 0; i = i - 1) {
        sum = sum + 1;
    }
    return sum;
}
