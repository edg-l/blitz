// Short-circuit evaluation of && and || with side effects (C17 6.5.13-14).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int calls;
int side(int v) { calls = calls + 1; return v; }
int main() {
    calls = 0;
    int r = side(0) && side(1);
    printf("%d %d\n", r, calls);
    r = side(1) || side(0);
    printf("%d %d\n", r, calls);
    r = side(2) && side(3);
    printf("%d %d\n", r, calls);
    r = !side(5);
    printf("%d %d\n", r, calls);
    int a = 5;
    int b = 0;
    printf("%d %d %d\n", a && b, a || b, !b);
    printf("%d\n", (a > 3) + (b < 1));
    printf("%d\n", a == 5 ? b ? 1 : 2 : 3);
    long big = 4294967296;
    printf("%d\n", big && 1);
    printf("%d\n", !big);
    int t = 0;
    if (a > 2 && (b == 0 || side(9))) { t = 1; }
    printf("%d %d\n", t, calls);
    return 0;
}

// OUTPUT: 0 1
// OUTPUT: 1 2
// OUTPUT: 1 4
// OUTPUT: 0 5
// OUTPUT: 0 1 1
// OUTPUT: 2
// OUTPUT: 2
// OUTPUT: 1
// OUTPUT: 0
// OUTPUT: 1 5
// EXIT: 0
