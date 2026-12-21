// A branch on the flags of an instruction whose value is used too, in the same
// block and in later ones.
//
// `n = n - 1; ... while (n > 0)` can branch on the `sub`'s own flags, and when
// extraction takes them (first-legal extraction does, which `-O0` uses), two
// things broke. The barrier sort moved the branch's flags chain -- the `proj1`
// and the `sub` -- to the end of its group, past the `proj0` that reads the
// `sub`'s value: a read before its definition. And the fast allocator loaded
// the `proj1`'s operand like any value, but a pair whose value half is
// projected keeps no slot of its own. The first was wrong code under the
// colouring allocator (this exited 3); the second a compile error.

extern int printf(char* fmt, ...);

__attribute__((noinline)) int f(int a, int b) {
    int d = a - b;
    int r = 0;
    if (d < 0) { r = 1; }
    if (d != 0) { r = r + 2; }
    if (d > 0) { r = r + 4; }
    return r + d;
}

int main(int argc, char** argv) {
    printf("%d %d %d\n", f(argc, 3), f(3, argc), f(argc, argc));
    int n = 10 + argc;
    do {
        n = n - 1;
    } while (n > 0);
    if (n != 0) {
        return 3;
    }
    return 0;
}

// OUTPUT: 1 8 0
// EXIT: 0
