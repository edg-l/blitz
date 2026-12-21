// Every lvalue form works as one: a variable, an element, a member, a
// dereference. Assignment is an expression, compound assignment evaluates its
// target once, and `&` and `++`/`--` apply to any of them (C17 6.3.2.1,
// 6.5.16, 6.5.2.4, 6.5.3.2).
//
// Assignment used to be four statement forms, one per lvalue shape, and
// compound assignment was rewritten to `a = a op b` before codegen, so
// `arr[i++] += 5` incremented `i` twice. `(*pp)++` on a pointer stepped one
// byte rather than one element, and `&arr[i]`, `&p->x`, `arr[i]++` and
// `a = b = c` were rejected. Found by probing the C surface against cc.

extern int printf(char* fmt, ...);
struct P { int x; long y; char c; };
int g;
int next(int* p) { *p = *p + 1; return *p; }
int main(int argc, char** argv) {
    int arr[6];
    for (int i = 0; i < 6; i++) { arr[i] = i * 10; }
    int i = 1;
    arr[i++] += 5;
    printf("%d %d %d\n", arr[1], arr[2], i);
    arr[i]++;
    ++arr[i];
    arr[i]--;
    printf("%d\n", arr[2]);
    int* p = &arr[3];
    printf("%d\n", *p);
    int** pp = &p;
    (*pp)++;
    printf("%d\n", *p);
    *pp += 1;
    printf("%d\n", **pp);
    int a;
    int b;
    int c;
    a = b = c = argc + 6;
    printf("%d %d %d\n", a, b, c);
    int k = 0;
    while ((k = k + 3) < 10) { }
    printf("%d\n", k);
    int x = 5;
    int y = (x += 2) * 2;
    printf("%d %d\n", x, y);
    struct P s;
    s.x = 1; s.y = 2; s.c = 3;
    struct P* sp = &s;
    sp->x += 10;
    sp->y <<= 3;
    s.c *= 7;
    int* fx = &s.x;
    long* fy = &sp->y;
    printf("%d %ld %d %d %ld\n", s.x, s.y, s.c, *fx, *fy);
    sp->x++;
    printf("%d\n", s.x);
    char ch = 120;
    ch += 10;
    printf("%d\n", ch);
    unsigned char uc = 250;
    uc += 10;
    printf("%d\n", uc);
    double d = 1.5;
    d *= 3;
    d -= 0.5;
    printf("%f\n", d);
    int q = 7;
    q /= 2.0;
    printf("%d\n", q);
    g = 3;
    g += next(&g);
    printf("%d\n", g > 0);
    int m[2][3];
    m[1][2] = 7;
    m[1][2] += 1;
    int* mp = &m[1][0];
    printf("%d %d\n", m[1][2], mp[2]);
    int r = 0;
    r |= 1 << 4;
    r ^= 3;
    r &= ~1;
    r >>= 1;
    r %= 5;
    printf("%d\n", r);
    int t = (a = 1, a + 1);
    printf("%d %d\n", t, a);
    return 0;
}

// OUTPUT: 15 20 2
// OUTPUT: 21
// OUTPUT: 30
// OUTPUT: 40
// OUTPUT: 50
// OUTPUT: 7 7 7
// OUTPUT: 12
// OUTPUT: 7 14
// OUTPUT: 11 16 21 11 16
// OUTPUT: 12
// OUTPUT: -126
// OUTPUT: 4
// OUTPUT: 4.000000
// OUTPUT: 3
// OUTPUT: 1
// OUTPUT: 8 8
// OUTPUT: 4
// OUTPUT: 2 1
// EXIT: 0
