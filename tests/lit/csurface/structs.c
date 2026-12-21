// Struct copy, by-value parameters, nesting, pointers to members and arrays of structs.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
struct P { int x; long y; char c; };
struct Q { struct P p; int arr[3]; double d; };
void bump(struct P* p) { p->x = p->x + 1; p->y = p->y * 2; }
int sum(struct P p) { p.x = p.x + 100; return p.x + (int)p.y + p.c; }
int main() {
    struct P a;
    a.x = 1; a.y = 10; a.c = 'A';
    struct P b;
    b = a;
    b.x = 50;
    printf("%d %d\n", a.x, b.x);
    bump(&a);
    printf("%d %ld\n", a.x, a.y);
    printf("%d %d\n", sum(a), a.x);
    struct Q q;
    q.p.x = 7; q.p.y = 8; q.p.c = 1;
    q.arr[0] = 1; q.arr[1] = 2; q.arr[2] = 3;
    q.d = 2.5;
    struct Q* qp = &q;
    printf("%d %ld %d %f\n", qp->p.x, qp->p.y, qp->arr[2], qp->d);
    printf("%ld %ld\n", sizeof(struct P), sizeof(struct Q));
    struct P arr[3];
    for (int i = 0; i < 3; i++) { arr[i].x = i; arr[i].y = i * 10; arr[i].c = 0; }
    printf("%d %ld\n", arr[2].x, arr[1].y);
    struct P* ap = arr;
    ap++;
    printf("%d\n", ap->x);
    return 0;
}

// OUTPUT: 1 50
// OUTPUT: 2 20
// OUTPUT: 187 2
// OUTPUT: 7 8 3 2.500000
// OUTPUT: 24 48
// OUTPUT: 2 10
// OUTPUT: 1
// EXIT: 0
