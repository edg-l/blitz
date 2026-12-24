// Compound literals: structs and arrays with a place of their own, scalars, as arguments,
// assigned, with their address taken, and set anew each time around.
//
// OUTPUT: 17 9
// OUTPUT: 8 12
// OUTPUT: 8 8 1
// OUTPUT: 1 1 0
// OUTPUT: 1 2 0
// OUTPUT: 1 3 0
// OUTPUT: 6 text
//
// EXIT: 0

extern int printf(const char *format, ...);

struct point { int x, y; };
struct line { struct point from, to; const char *name; };

__attribute__((noinline)) int length(struct point p) { return p.x * p.x + p.y * p.y; }
__attribute__((noinline)) int sum(const int *values, int count) {
    int total = 0;
    for (int i = 0; i < count; i++) total += values[i];
    return total;
}

int main(int argc, char **argv) {
    struct point p = (struct point){argc, 4};
    printf("%d %d\n", length(p), length((struct point){.y = 3 * argc}));
    printf("%d %d\n", sum((int[]){1, 2, argc, 4}, 4), (int)sizeof((int[]){1, 2, 3}));
    struct point *q = &(struct point){7, 8};
    q->x += argc;
    p = *q;
    printf("%d %d %d\n", p.x, p.y, (struct line){{1, 2}, {.y = argc}, "l"}.to.y);
    for (int i = 0; i < 3; i++) {
        int *counts = (int[3]){[1] = i};
        counts[0]++;
        counts[1] += counts[0];
        printf("%d %d %d\n", counts[0], counts[1], counts[2]);
    }
    int n = (int){5} + argc;
    printf("%d %s\n", n, (char[]){"text"});
    return 0;
}
