// PASSES: -closed-form
// EXIT: 10
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// comparison against bound 10 (immediate fused into cmp via X86CmpI)
// CHECK: cmp    {{[a-z0-9]+}},0xa
// The body is laid after the header, so the conditional leaves the loop and
// the fallthrough enters it.
// CHECK: jge
// loop body: add 1, the constant a lea displacement
// CHECK: inc    {{[a-z0-9]+}}

int main() {
    int i = 0;
    int sum = 0;
    for (; i < 10; i = i + 1) {
        sum = sum + 1;
    }
    return sum;
}
