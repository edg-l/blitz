// `musttail` calls leave by a jump at every level. Each chain here is deep enough to run
// out of stack if one of its calls is an ordinary one.
//
// OUTPUT: 1 0
// OUTPUT: 21000204 1000005
// OUTPUT: 3000000 1500055.5
// OUTPUT: 3000003 4500001500000
// OUTPUT: 20 3000010
// OUTPUT: 3000000 7
// EXIT: 0

int printf(const char *, ...);

int is_odd(int n);
__attribute__((noinline)) int is_even(int n) {
    if (n == 0) return 1;
    __attribute__((musttail)) return is_odd(n - 1);
}
__attribute__((noinline)) int is_odd(int n) {
    if (n == 0) return 0;
    __attribute__((musttail)) return is_even(n - 1);
}

// Nine arguments, three of them on the stack, each taking the place of another.
__attribute__((noinline)) long turn_back(int n, long a, long b, long c, long d, long e, long f, long g, long h);
__attribute__((noinline)) long turn(int n, long a, long b, long c, long d, long e, long f, long g, long h) {
    if (n == 0) return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h;
    __attribute__((musttail)) return turn_back(n - 1, h, a, b, c, d, e, g, f + 1);
}
__attribute__((noinline)) long turn_back(int n, long a, long b, long c, long d, long e, long f, long g, long h) {
    if (n == 0) return a - b + c - d + e - f + g - h;
    __attribute__((musttail)) return turn(n - 1, b, c, d, e, f, a, h, g + 1);
}

// A local that some call was given the address of.
int *seen;
__attribute__((noinline)) void see(int *p) { seen = p; }
__attribute__((noinline)) int escapes(int n, int sum) {
    int local = sum + 1;
    see(&local);
    if (n == 0) return sum;
    __attribute__((musttail)) return escapes(n - 1, *seen);
}

// Ten floats: two on the stack.
__attribute__((noinline)) double floats(int n, double a, double b, double c, double d, double e, double f, double g, double h, double i, double j) {
    if (n == 0) return a + b + c + d + e + f + g + h + i + j;
    __attribute__((musttail)) return floats(n - 1, j, a, b, c, d, e, f, g, h, i + 0.5);
}

struct pair { long a, b; };
struct big { long v[5]; };
__attribute__((noinline)) struct pair pairs(int n, struct pair p) {
    if (n == 0) return p;
    p.a += 1; p.b += n;
    __attribute__((musttail)) return pairs(n - 1, p);
}
// Passed on the stack and returned through memory.
__attribute__((noinline)) struct big bigs(int n, struct big s) {
    if (n == 0) return s;
    long first = s.v[0];
    for (int i = 0; i < 4; i++) s.v[i] = s.v[i + 1];
    s.v[4] = first + 1;
    __attribute__((musttail)) return bigs(n - 1, s);
}

// An interpreter: every step jumps to the next through a table.
typedef int (*Step)(const char *code, int acc, int left);
extern Step steps[3];
__attribute__((noinline)) int add(const char *code, int acc, int left) {
    __attribute__((musttail)) return steps[*code](code + 1, acc + 1, left);
}
__attribute__((noinline)) int loop(const char *code, int acc, int left) {
    if (left == 0) { __attribute__((musttail)) return steps[2](code, acc, 0); }
    __attribute__((musttail)) return steps[0](code - 3, acc, left - 1);
}
__attribute__((noinline)) int stop(const char *code, int acc, int left) { return acc + left; }
Step steps[3] = {add, loop, stop};

// Small enough to be inlined into each other, and into an ordinary call.
static int down(int n, int acc);
static int step(int n, int acc) { __attribute__((musttail)) return down(n - 1, acc + 1); }
static int down(int n, int acc) {
    if (n <= 0) return acc;
    __attribute__((musttail)) return step(n, acc);
}

int drained;
__attribute__((noinline)) void drain(int n) {
    if (n == 0) return;
    drained++;
    __attribute__((musttail)) return drain(n - 1);
}

int main(void) {
    int n = 3000000;
    printf("%d %d\n", is_even(n), is_odd(n));
    printf("%ld %ld\n", turn(n, 1, 2, 3, 4, 5, 6, 7, 8), turn(n + 1, 1, 2, 3, 4, 5, 6, 7, 8));
    printf("%d %.1f\n", escapes(n, 0), floats(n + 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    struct pair p = pairs(n, (struct pair){3, 0});
    printf("%ld %ld\n", p.a, p.b);
    struct big s = {{1, 2, 3, 4, 5}};
    s = bigs(5, s);
    long t = 0;
    for (int i = 0; i < 5; i++) t += s.v[i];
    s = bigs(n, s);
    printf("%ld %ld\n", t, s.v[0] + s.v[1] + s.v[2] + s.v[3] + s.v[4] - t + 10);
    drain(n);
    printf("%d %d\n", drained, down(5, 2));
    char code[4] = {0, 0, 1, 0};
    return steps[0](code, 0, n) == 3 * n + 3 ? 0 : 1;
}
