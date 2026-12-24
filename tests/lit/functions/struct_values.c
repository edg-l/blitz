// OUTPUT: 126 125 124
// OUTPUT: 6
// OUTPUT: 3.75 9
// OUTPUT: 9 4
// OUTPUT: 4 3 1
// OUTPUT: 37 54 81 118 15
// OUTPUT: 4607182418800017408
// OUTPUT: 1033
// OUTPUT: 9 9
// OUTPUT: 5
// OUTPUT: 20 5
// OUTPUT: 125
// OUTPUT: 9 1
//
// EXIT: 0
// Structs as parameters and results: in registers, on the stack and through a pointer.
extern int printf(char* fmt, ...);

struct rgb { char r, g, b; };
struct point { double x, y; };
struct mixed { float weight; int id; };
struct pair { long key; double value; };
struct five { int v[5]; };
struct matrix { double m[2][2]; long rank; };
union word { double d; long bits; };
struct list { struct pair head; struct list* next; };

__attribute__((noinline)) struct rgb invert(struct rgb c) {
    struct rgb out = {127 - c.r, 127 - c.g, 127 - c.b};
    return out;
}
__attribute__((noinline)) struct point add(struct point a, struct point b) {
    return (struct point){a.x + b.x, a.y + b.y};
}
__attribute__((noinline)) struct mixed heavier(struct mixed m, float by) {
    m.weight += by;
    m.id++;
    return m;
}
__attribute__((noinline)) struct pair swap(struct pair p) {
    struct pair q = {(long)p.value, (double)p.key};
    return q;
}
__attribute__((noinline)) struct five rotate(struct five f, int by) {
    struct five out;
    for (int i = 0; i < 5; i++) out.v[i] = f.v[(i + by) % 5];
    f.v[0] = -1;
    return out;
}
struct matrix multiply(struct matrix a, struct matrix b) {
    struct matrix c = {{{0}}, a.rank + b.rank};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++) c.m[i][j] += a.m[i][k] * b.m[k][j];
    return c;
}
long bits_of(union word w) { return w.bits; }

// The struct does not fit the one register left, and the int behind it takes that one.
__attribute__((noinline)) long last(long a, long b, long c, long d, long e, struct rgb s,
                                    struct point p, struct five five, int z) {
    return a + b * 2 + c * 3 + d * 4 + e * 5 + s.b * 6 + (long)p.y * 7 + five.v[4] * 8 + z * 9;
}
__attribute__((noinline)) struct list push(struct list* next, struct pair head) {
    struct list l = {head, next};
    return l;
}
struct point apply(struct point (*f)(struct point, struct point), struct point p) {
    return f(p, p);
}
// A struct argument is the callee's own.
__attribute__((noinline)) long countdown(struct matrix m, long sum) {
    if (m.rank == 0) return sum;
    m.rank--;
    m.m[0][0] += 1.0;
    return countdown(m, sum + (long)m.m[0][0]);
}

struct matrix global_matrix = {{{1, 2}, {3, 4}}, 5};

// Each call gets the global as it is, whatever the last one did to its own.
__attribute__((noinline)) long again(struct matrix m, int n, long sum) {
    if (n == 0) return sum + (long)m.m[0][0];
    m.m[0][0] += 1.0;
    return again(global_matrix, n - 1, sum + (long)m.m[0][0]);
}

int main() {
    struct rgb c = invert((struct rgb){1, 2, 3});
    printf("%d %d %d\n", c.r, c.g, c.b);
    printf("%g\n", add((struct point){1, 2}, (struct point){3, 4}).y);
    struct mixed m = heavier(heavier((struct mixed){1.5f, 7}, 2.0f), 0.25f);
    printf("%g %d\n", m.weight, m.id);
    struct pair p = swap(swap((struct pair){9, 4.0}));
    printf("%ld %g\n", p.key, p.value);
    struct five f = {{1, 2, 3, 4, 5}};
    struct five r = rotate(rotate(f, 1), 2);
    printf("%d %d %d\n", r.v[0], r.v[4], f.v[0]);
    struct matrix sq = multiply(global_matrix, multiply(global_matrix, global_matrix));
    printf("%g %g %g %g %ld\n", sq.m[0][0], sq.m[0][1], sq.m[1][0], sq.m[1][1], sq.rank);
    printf("%ld\n", bits_of((union word){1.0}));
    printf("%ld\n", last(1, 2, 3, 4, 5, c, (struct point){0, 11}, f, 13));
    struct list one = push(0, p), two = push(&one, swap(p));
    printf("%g %ld\n", two.head.value, two.next->head.key);
    printf("%g\n", apply(add, (struct point){2.5, 3.5}).x);
    printf("%ld %ld\n", countdown(global_matrix, 0), global_matrix.rank);
    printf("%d\n", (c.r > 100 ? c : invert(c)).g);
    printf("%ld %g\n", again(global_matrix, 4, 0), global_matrix.m[0][0]);
    return 0;
}
