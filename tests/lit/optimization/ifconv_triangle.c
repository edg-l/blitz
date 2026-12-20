// A triangle whose arm only passes the join a value that already exists becomes
// a cmov: no conditional jump is left in `pick`.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 7
// OUTPUT: 3

int printf(char *fmt, ...);

__attribute__((noinline)) int pick(int x, int y) {
    int r = 7;
    if (x > y) {
        r = y;
    }
    return r;
}

int main(int argc, char** argv) {
    printf("%d\n", pick(argc, 5));
    printf("%d\n", pick(argc + 9, 3));
    return 0;
}

// CHECK-LABEL: # pick
// CHECK: cmov
// CHECK-NOT: {{j(g|l|ge|le|e|ne|a|b)\s}}
// CHECK-LABEL: # main
