// Pointers to functions: in variables, structs, tables and typedefs, as parameters and results,
// with and without `&` and `*`, variadic, `ms_abi`, and pointers to arrays.
//
// OUTPUT: -1 0 2 3 5 7 7 9 | 25
// OUTPUT: 0 8 42
// OUTPUT: 1.50 2.50 1
// OUTPUT: 1 2.5 3 4 5 6 7.25
// OUTPUT: 25 32
// OUTPUT: 3
// OUTPUT: bye
//
// EXIT: 0

extern int printf(const char *, ...);
extern void qsort(void *base, unsigned long n, unsigned long size, int (*cmp)(const void *, const void *));
typedef int (*binary)(int, int);
typedef double unary(double);
struct op { const char *name; binary f; int (*(*pick)(int))(int, int); };
static int add(int a, int b) { return a + b; }
static int sub(int a, int b) { return a - b; }
static int mul(int a, int b) { return a * b; }
static double half(double x) { return x / 2; }
static binary choose(int i) { return i ? mul : add; }
static int (*choose2(int i))(int, int) { return i ? &sub : *add; }
struct op ops[] = { {"add", add, choose}, {"sub", &sub, choose2}, {.name = "mul", .f = mul} };
int (*table[3])(int, int) = { add, sub, mul };
unary *u = half;
static int cmp(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return x < y ? -1 : x > y; }
__attribute__((noinline)) int apply(int f(int, int), int a, int b) { return f(a, b); }
__attribute__((noinline)) int many(int (*f)(const char *, ...), int a, double d, long c, int e, int g, int h, double k) { return f("%d %.1f %ld %d %d %d %.2f\n", a, d, c, e, g, h, k); }
__attribute__((noinline)) int row(int (*m)[4], int i) { int (*q)[4] = m + i; return (*q)[1] + q[-1][2] + (int)sizeof *q; }
static void bye(void) { printf("bye\n"); }
__attribute__((ms_abi, noinline)) long win(long a, long b, double c, long d, long e) { return a + 2 * b + (long)c + 3 * d + e; }
int main(int argc, char **argv) {
    int v[8] = {5, 3, 9, -1, 7, 7, 0, 2}, m[3][4] = {{1,2,3,4},{5,6,7,8},{9,10,11,12}};
    qsort(v, 8, sizeof v[0], cmp);
    for (int i = 0; i < 8; i++) printf("%d ", v[i]);
    printf("| %d\n", row(m, 1));
    int s = 0;
    for (int i = 0; i < 3; i++) { s = ops[i].f(s, i + 3); if (ops[i].pick) s += ops[i].pick(argc)(s, 2); s ^= table[i](s, argc); }
    printf("%d %d %d\n", s, apply(sub, 9, argc), (argc > 1 ? add : mul)(6, 7));
    printf("%.2f %.2f %d\n", u(3.0), (*u)(5.0), table[1] == sub && table[0] != sub && !!u);
    many(printf, argc, 2.5, 3, 4, 5, 6, 7.25);
    long (__attribute__((ms_abi)) *w)(long, long, double, long, long) = win;
    printf("%ld %lu\n", w(argc, 2, 3.5, 4, 5), sizeof(int (*)(int)) + sizeof(int (*[3])[2]));
    void *raw = (void *)add; printf("%d\n", ((int (*)(int, int))raw)(1, 2));
    void (*volatile stop)(void) = bye; stop();
    return 0;
}
