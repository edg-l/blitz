// PASSES: -closed-form
// A self tail call is a loop before the inliner and the loop passes run.
//
// `sum` is then not recursive, so it is inlined into `main`, and the mask its total
// carries in the call argument moves out of the loop. `swap` replaces both parameters
// at once from each other. `chain` passes the address of its own array to the next
// invocation, which reads it after filling its own: the frames must stay apart.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # chain
// CHECK: call
// CHECK-LABEL: # main
// CHECK-NOT: <sum>
// CHECK: jg
// CHECK: and    {{[a-z0-9]+}},0xffff

extern int printf(char* fmt, ...);

int sum(int n, int acc) {
    if (n <= 0) {
        return acc & 65535;
    }
    return sum(n - 1, (acc + n * 3) & 65535);
}

__attribute__((noinline)) int swap(int n, int a, int b) {
    if (n <= 0) {
        return a * 100 + b;
    }
    return swap(n - 1, b, a + 1);
}

__attribute__((noinline)) int chain(int n, int* q) {
    if (n <= 0) {
        return q[1];
    }
    int a[4];
    for (int i = 0; i < 4; i = i + 1) {
        a[i] = n * 10 + i;
    }
    a[1] = a[0] + q[1];
    return chain(n - 1, a);
}

int main(int argc, char** argv) {
    int q[4];
    q[1] = 7;
    printf("%d\n", sum(300 * argc, argc));
    printf("%d\n", swap(5 * argc, 3, 8));
    printf("%d\n", chain(4 * argc, q));
    return 0;
}

// OUTPUT: 4379
// OUTPUT: 1006
// OUTPUT: 107
// EXIT: 0
