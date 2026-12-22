// A loop that only counts and sums is replaced by its result.
//
// `triangle` has one total over the counter and `two` a second one, wider than the
// counter, over a value the loop leaves alone. `to_the_limit` runs forever for the
// largest `n`, so it stays a loop. `stores` writes memory and `leaves` has a second way
// out, and they stay too.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # triangle
// CHECK: imul
// CHECK-NOT: jl
// CHECK: ret
// CHECK-LABEL: # two
// CHECK: imul
// CHECK-NOT: jg
// CHECK: ret
// CHECK-LABEL: # to_the_limit
// CHECK: jle
// CHECK-LABEL: # leaves

extern int printf(char* fmt, ...);

__attribute__((noinline)) int triangle(int n) {
    int t = 0;
    for (int i = 0; i < n; i = i + 1) {
        t = t + i;
    }
    return t;
}

__attribute__((noinline)) long two(int n, int x) {
    long t = 0;
    int u = 0;
    while (n > 0) {
        t = t + (long)n * 5 + x;
        u = u + 3;
        n = n - 1;
    }
    return t * 1000 + u;
}

__attribute__((noinline)) int to_the_limit(int n) {
    int t = 0;
    for (int i = 0; i <= n; i = i + 1) {
        t = t + i;
    }
    return t;
}

__attribute__((noinline)) int leaves(int n) {
    int t = 0;
    for (int i = 0; i < n; i = i + 1) {
        t = t + i;
        if (t == 15) {
            break;
        }
    }
    return t;
}

int main(int argc, char** argv) {
    printf("%d %d %d\n", triangle(argc - 5), triangle(argc), triangle(1000 * argc));
    printf("%ld %ld\n", two(0, argc), two(50000 * argc, 7));
    printf("%d\n", to_the_limit(100 * argc));
    printf("%d %d\n", leaves(4 * argc), leaves(100 * argc));
    return 0;
}

// OUTPUT: 0 0 499500
// OUTPUT: 0 6250475150000
// OUTPUT: 5050
// OUTPUT: 6 15
// EXIT: 0
