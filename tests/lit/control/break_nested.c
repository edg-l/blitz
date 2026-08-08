// EXIT: 6
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// The outer guard, run once, leaving the loop.
// CHECK: cmp    {{[a-z0-9]+}},0x3
// CHECK: jge
// The inner guard, the same way round.
// CHECK: cmp    {{[a-z0-9]+}},0xa
// CHECK: jge
// The break: it leaves the inner loop only, so it lands where the inner loop's
// own exit does, and the layout puts that block next -- a conditional out, no
// unconditional jump behind it.
// CHECK: cmp    {{[a-z0-9]+}},0x2
// CHECK: je
// Both back edges are the conditional, and nothing in the function jumps
// unconditionally.
// CHECK: jl
// CHECK: jl
// CHECK-NOT: jmp

// break only exits the inner loop
int main() {
    int count = 0;
    for (int i = 0; i < 3; i = i + 1) {
        for (int j = 0; j < 10; j = j + 1) {
            if (j == 2) {
                break;
            }
            count = count + 1;
        }
    }
    // inner loop runs 2 iterations (j=0,1) x 3 outer = 6
    return count;
}
