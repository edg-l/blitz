// A small function is inlined although it is part of a cycle of calls, as `release` is: what it frees may
// hold values that are released in turn. Another function of the cycle stays one.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// CHECK-LABEL: # drop_all
// CHECK-NOT: <release>
// CHECK: call
// CHECK: ret
//
// Of two small functions that call each other one is left.
//
// OUTPUT: 5 10744 1 1 1 0 570 229 349
// EXIT: 0
extern int printf(const char *f, ...);

struct value { int count; int id; struct value *held[2]; };

int freed, order;
void destroy(struct value *v);

static inline void release(struct value *v) {
    if (v && --v->count <= 0) destroy(v);
}

__attribute__((noinline)) void destroy(struct value *v) {
    freed++;
    order = order * 7 + v->id & 0xffff;
    for (int i = 0; i < 2; i++) release(v->held[i]);
}

__attribute__((noinline)) void drop_all(struct value **v, int n) {
    for (int i = 0; i < n; i++) release(v[i]);
}

static int odd(unsigned n);
static int even(unsigned n) { return n == 0 ? 1 : odd(n - 1); }
static int odd(unsigned n) { return n == 0 ? 0 : even(n - 1); }

// Three around, each with a way into the next and into itself.
static int a(int n, int x);
static int b(int n, int x) { return n <= 0 ? x : a(n - 1, x * 3) + 1; }
static int c(int n, int x) { return n <= 0 ? x - 1 : b(n - 2, x ^ n); }
static int a(int n, int x) { return n <= 0 ? x + 2 : c(n - 1, x & 1023) + b(n - 3, x & 511); }

int main(int argc, char **argv) {
    struct value v[6] = {{1, 1, {0, 0}}, {2, 2, {v, 0}}, {1, 3, {v + 1, 0}},
                         {1, 4, {v + 1, v + 2}}, {3, 5, {0, 0}}, {1, 6, {v + 4, v + 4}}};
    struct value *roots[3] = {v + 3, 0, v + 5};
    drop_all(roots, 3);
    printf("%d %d %d ", freed, order, v[4].count);
    printf("%d %d %d ", even(10 * argc), odd(7 * argc), even(3));
    printf("%d %d %d\n", a(9 + argc, 5), b(6, 7), c(8, argc));
    return 0;
}
