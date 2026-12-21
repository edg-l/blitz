// A function argument is an assignment-expression (C17 6.5.2.2p1): every
// operator but the comma, which stays the argument separator.
//
// Arguments used to parse at the same binding power as `||`, so `f(a || b)` was
// a parse error, and a conditional's else branch parsed as a full expression,
// so in `f(a ? b : c, d)` it would have taken `, d` as a comma operator.

extern int printf(char* fmt, ...);

int pick(int a, int b) {
    return a * 10 + b;
}

int main(int argc, char** argv) {
    int a = argc;
    int b = 0;
    printf("%d %d %d\n", a && b, a || b, !b);
    printf("%d\n", pick(a ? 3 : 4, 5));
    printf("%d\n", pick(b || a, a > 0 ? b ? 1 : 2 : 3));
    int c = (a, b, 7);
    printf("%d\n", c);
    printf("%d\n", -a * 3 + ~b);
    return 0;
}

// OUTPUT: 0 1 1
// OUTPUT: 35
// OUTPUT: 12
// OUTPUT: 7
// OUTPUT: -4
// EXIT: 0
