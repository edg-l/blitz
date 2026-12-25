// A `goto *` through a table that nothing else names jumps on the index, with no load from
// the table. One that is read elsewhere, or written, stays a table.
//
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # step
// CHECK-NOT: [rip+{{.*}}table
// CHECK: jmp {{ *}}QWORD PTR

// OUTPUT: 7 3 7 -1 3
// OUTPUT: 2 1
// OUTPUT: 1 2 2
// EXIT: 0

int printf(const char *, ...);
// Out of the labels' order, one of them twice, and one element by its place.
__attribute__((noinline)) int step(int which) {
    static const void *const table[6] = {&&three, &&seven, &&three, [5] = &&minus, [3] = &&seven};
    goto *table[which];
seven: return 7;
minus: return -1;
three: return 3;
}
__attribute__((noinline)) int read_too(int which) {
    static void *table[] = {&&one, &&two};
    void *where = table[1 - which];
    if (which > 1) goto *where;
    goto *table[which];
one: return where == table[1] ? 1 : -1;
two: return where == table[0] ? 2 : -2;
}
__attribute__((noinline)) int written(int which) {
    static void *table[] = {&&one, &&two};
    goto *table[which];
one: table[0] = &&two; return 1;
two: return 2;
}
int main(void) {
    printf("%d %d %d %d %d\n", step(1), step(0), step(3), step(5), step(2));
    int a = read_too(1), b = read_too(0);
    printf("%d %d\n", a, b);
    a = written(0); b = written(0);
    printf("%d %d %d\n", a, b, written(1));
    return 0;
}
