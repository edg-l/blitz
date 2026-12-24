// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// Initializers, of globals and of locals: braces left out, designators, strings, addresses.
// OUTPUT: 1/1,2/2,0/0,-4/-4,0/0,0/0,7/7,8/8,
// OUTPUT: 32 32 6 1
// OUTPUT: 1 2 3 0
// OUTPUT: first: 980 1 2 3 4 2.5 1069547520
// OUTPUT: second: 115120 0 0 0 -7 0.25 0
// OUTPUT: local: 980 1 2 3 4 2.5 1069547520
// OUTPUT: copy: 980 9 2 3 4 2.5 1069547520
// OUTPUT: zero one 1 0 -4 fffffffffffffff 0.333333
// OUTPUT: inner: 00 0 1 2 3 4.5 6
// OUTPUT: 1,2,0,3;0,0,5,6;8,0,0,4;0,9,0,10;11,0,0,0;12
// EXIT: 0

extern int printf(char *fmt, ...);

struct point { short x; int y; };
struct shape { char name[6]; struct point corners[2]; double area; union { int i; float f; } u; };

int table[] = {1, 2, [6] = 7, 8, [3] = -4};
struct point flat[2] = {1, 2, 3};
struct shape shapes[] = {
    {"box", {{1, 2}, {3, 4}}, 2.5, {.f = 1.5f}},
    {.area = 1.0 / 4, .corners[1].y = -7, .name = "sixsix"},
};
struct mixed { int tag; union { long l; struct { short lo, hi; }; }; int last; };
// What follows a designator goes on from the part it names.
struct mixed mixes[] = {{1, 2, 3}, {.hi = 5, 6}, [3].l = 9, 10, 11, [2] = {.last = 4, .tag = 8}};
struct shape inner = {.corners[0].y = 1, 2, 3, 4.5, 6};
char *words[] = {"zero", "one", 0};
int *middle = &table[3];
short *corner = &shapes[1].corners[1].x;
unsigned long mask = ~0ul >> 4;
static float third = 1.0f / 3;

static void show(char *what, struct shape *s) {
    printf("%s: %d%d %d %d %d %d %g %d\n", what, s->name[0], s->name[5], s->corners[0].x,
           s->corners[0].y, s->corners[1].x, s->corners[1].y, s->area, s->u.i);
}

int main(int argc, char **argv) {
    int locals[] = {argc, argc + 1, [6] = 7, argc * 8, [3] = -4};
    struct shape one = {"box", {{argc, 2}, {3, argc + 3}}, 2.5, {.f = 1.5f}};
    struct shape two = one;
    char text[] = "sized";
    int big[200] = {argc};
    int sum = 0;
    two.corners[0].x = 9;
    for (int i = 0; i < 200; i++) sum += big[i];
    for (int i = 0; i < 8; i++) printf("%d/%d,", table[i], locals[i]);
    printf("\n%d %d %d %d\n", (int)sizeof table, (int)sizeof locals, (int)sizeof text, sum);
    printf("%d %d %d %d\n", flat[0].x, flat[0].y, flat[1].x, flat[1].y);
    show("first", &shapes[0]);
    show("second", &shapes[1]);
    show("local", &one);
    show("copy", &two);
    printf("%s %s %d %d %d %lx %g\n", words[0], words[1], words[2] == 0, middle[-1], *middle,
           mask, third);
    show("inner", &inner);
    for (int i = 0; i < (int)(sizeof mixes / sizeof *mixes); i++)
        printf("%d,%d,%d,%d;", mixes[i].tag, mixes[i].lo, mixes[i].hi, mixes[i].last);
    corner[0] = 12;
    printf("%d\n", shapes[1].corners[1].x);
    return 0;
}
