// EXIT: 5
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// Infinite loop with early return: it is left where the test at its end fails.
// CHECK: je
// CHECK: jne
// CHECK: ret

int main() {
    int i = 0;
    for (;;) {
        if (i == 5) {
            return i;
        }
        i = i + 1;
    }
    return 0;
}
