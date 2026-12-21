// A pure call whose result only another call reads lives or dies with that call.
//
// In `nest(m - 1, nest(m, n - 1))` the inner call's result is read by the outer
// call's argument list and by nothing in the e-graph, so both calls are
// candidates for dead-pure-call elimination. The outer one is read by `return`
// and stays; the inner one must stay with it. Deciding the inner call against a
// set that assumed every candidate removed deleted it and left the outer call
// with no argument, a compile error at -O1.
//
// The second half is the other direction: a chain nobody reads at all goes
// entirely, so `main` keeps only the call whose result is printed and printf.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// CHECK-COUNT-2: call

extern int printf(char* fmt, ...);

__attribute__((noinline))
int nest(int m, int n) {
    if (m == 0) {
        return n + 1;
    }
    if (n == 0) {
        return nest(m - 1, 1);
    }
    return nest(m - 1, nest(m, n - 1));
}

int main(int argc, char** argv) {
    int unread = nest(1, nest(1, argc));
    printf("%d\n", nest(2, argc + 2));
    return 0;
}

// OUTPUT: 9
// EXIT: 0
