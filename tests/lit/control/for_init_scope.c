// PASSES: -closed-form
// A declaration in a `for` init is scoped to the loop (C11 6.8.5p5).
//
// The parser used to emit the init as a statement of the enclosing block, ahead
// of the loop, so `for (int x = 10; ...)` displaced an outer `x` for the rest of
// that block: the final `x` printed 12 instead of 1 with no diagnostic. Found by
// probing the C surface against cc.

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int x = argc;
    for (int x = 10; x < 12; x++) {
        printf("%d\n", x);
    }
    printf("%d\n", x);

    int i = 100;
    for (int i = 0; i < 2; i++) {
        printf("%d\n", i * 2);
    }
    printf("%d\n", i);

    int n = 0;
    for (n = 5; n < 7; n++) {
    }
    printf("%d\n", n);
    return 0;
}

// OUTPUT: 10
// OUTPUT: 11
// OUTPUT: 1
// OUTPUT: 0
// OUTPUT: 2
// OUTPUT: 100
// OUTPUT: 7
// EXIT: 0
