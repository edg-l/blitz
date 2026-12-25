// Statement expressions, with loops, returns and structs in them, and _Generic by every kind of type.

// OUTPUT: 7 9 1
// OUTPUT: 6 -100
// OUTPUT: 11 2 6
// OUTPUT: int unsigned long float double string P other int
// OUTPUT: long char
// OUTPUT: 2
// OUTPUT: 11
// OUTPUT: 43
// OUTPUT: 6
// EXIT: 0

int printf(const char *, ...);
typedef int __typeof_a;
struct P { int x, y; };
__attribute__((noinline)) int find(int *a, int n, int k) {
    int r = ({ int at = -1; for (int i = 0; i < n; i++) { if (a[i] == k) { at = i; break; } } at; });
    return r * 2 + ({ if (r < 0) return -100; r; });
}
int main(void) {
    int a[] = {3, 9, 4}; struct P p = {1, 2}; float f = 1; char c = 'a'; int calls = 0;
    printf("%d %d %d\n", ({ __typeof_a x_ = (3); __typeof_a y_ = (7); x_ > y_ ? x_ : y_; }), ({ __typeof_a x_ = (a[1]); __typeof_a y_ = (({ calls++; 5; })); x_ > y_ ? x_ : y_; }), calls);
    printf("%d %d\n", find(a, 3, 4), find(a, 3, 5));
    struct P q = ({ struct P t = p; t.x += 10; t; });
    printf("%d %d %d\n", q.x, q.y, ({ struct P t = q; t.y *= 3; t; }).y);
    printf("%s %s %s %s %s %s %s %s %s\n", _Generic((1), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic((1u), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic((1L + 1), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic((f), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic((f * 1.0), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic(("x"), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic((p), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic((&p), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic((c + c), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"));
    printf("%s %s\n", _Generic((({ long z = 1; z; })), int: "int", unsigned: "unsigned", long: "long", double: "double", float: "float", char *: "string", struct P: "P", default: "other"), _Generic(c, char: "char", int: "int"));
    printf("%d\n", (int)sizeof(({ short s = 1; s; })));
    ({ calls = 5; });
    for (int i = 0; ({ calls += i; i < 3; }); i++) ;
    printf("%d\n", calls);
    int s = 0;
    for (int i = 0; i < 5; i++) s += ({ int v; switch (i) { case 1: v = 10; break; case 3: v = 30; break; default: v = 1; } v; });
    printf("%d\n", s);
    int z = 5; int *zp = ({ &z; }); *zp = 6; printf("%d\n", z);
    return 0;
}
