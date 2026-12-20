// `&&`, `||` and `!` in a condition lower as branches: no 0/1 value is built
// for either operand, and the right operand runs only when the left one has not
// decided -- `hits` counts how often `bump` ran.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 3 2 1
// OUTPUT: hits 0
// OUTPUT: hits 1

extern int printf(char* fmt, ...);

__attribute__((noinline)) int bump(int* hits, int v) {
    *hits = *hits + 1;
    return v;
}

__attribute__((noinline)) int both(int x, int y) {
    if (x > 0 && y > 0) {
        return 3;
    }
    if (x < 0 || !(y < 0)) {
        return 2;
    }
    return 1;
}

int main(int argc, char** argv) {
    printf("%d %d %d\n", both(argc, 2), both(-argc, -2), both(0, -2));
    int hits = 0;
    // The left side of `&&` fails and the left side of `||` holds, so neither
    // right side runs.
    if (argc > 5 && bump(&hits, 1)) {
        hits = hits + 10;
    }
    if (argc > 0 || bump(&hits, 1)) {
        printf("hits %d\n", hits);
    }
    // Here the left side of `&&` holds, so the right side runs once.
    if (argc > 0 && bump(&hits, 0)) {
        hits = hits + 10;
    }
    printf("hits %d\n", hits);
    return 0;
}

// CHECK-LABEL: # both
// CHECK-NOT: set
// CHECK-NOT: cmov
// CHECK-LABEL: # main
