// Declarations take C's full form: several declarators sharing one set of
// specifiers, each with its own `*`s and initializer (C17 6.7, 6.7.6), and the
// specifiers in any order and combination (6.7.2p2).
//
// An initializer used to parse as a full expression, so `int a = 1, b = 2;`
// was `int a = (1, b = 2)`: it assigned an outer `b` and left `a` at 2, with no
// diagnostic. `long long`, `short int`, `signed char` and the other multi-word
// specifiers did not parse, and neither did `else if`. Found by probing the C
// surface against cc.

extern int printf(char* fmt, ...);
struct S { int v; };
int main(int argc, char** argv) {
    int b = 5;
    {
        int a = 1, b = 2;
        printf("%d %d\n", a, b);
    }
    printf("%d\n", b);
    int x = argc, *p = &x, arr[3], y;
    arr[0] = 7; arr[1] = 8; arr[2] = 9;
    y = arr[1] + *p;
    printf("%d %d %d\n", x, y, arr[2]);
    int *q, r = 4;
    q = &r;
    printf("%d %ld\n", *q, sizeof(int*));
    long long big = 1, other = big + 1;
    printf("%ld %ld\n", big, other);
    unsigned short int us = 65535;
    long unsigned int lu = 3;
    signed char sc = -5;
    short int si = -7;
    signed s = -9;
    printf("%d %lu %d %d %d\n", us, lu, sc, si, s);
    struct S s1, *sp = &s1;
    sp->v = 42;
    printf("%d\n", s1.v);
    int t = 0;
    for (int i = 0, j = 10; i < j; i++, j--) { t += i * j; }
    printf("%d\n", t);
    int c1 = argc;
    if (c1 == 0) { c1 = 100; } else if (c1 == 1) { c1 = 200; } else if (c1 == 2) { c1 = 300; } else { c1 = 400; }
    printf("%d\n", c1);
    return 0;
}

// OUTPUT: 1 2
// OUTPUT: 5
// OUTPUT: 1 9 9
// OUTPUT: 4 8
// OUTPUT: 1 2
// OUTPUT: 65535 3 -5 -7 -9
// OUTPUT: 42
// OUTPUT: 70
// OUTPUT: 200
// EXIT: 0
