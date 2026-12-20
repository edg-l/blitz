// A comparison stored as a value and then tested is a branch on the comparison:
// no `setcc` reads the flag out only for a `test` to read it back.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 3
// OUTPUT: 4

extern int printf(char* fmt, ...);

__attribute__((noinline)) int below(int x, int y) {
    int lt = x < y;
    if (lt) {
        return 3;
    }
    return 4;
}

int main(int argc, char** argv) {
    printf("%d\n", below(argc, 5));
    printf("%d\n", below(argc + 9, 3));
    return 0;
}

// CHECK-LABEL: # below
// CHECK-NOT: set
// CHECK: {{j(l|ge)\s}}
// CHECK-LABEL: # main
