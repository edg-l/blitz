// One condition picks an argument and is branched on after the call. The call overwrites the
// flags whether or not it returns something, so the comparison is made again.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # told
// CHECK: test
// CHECK: call
// CHECK: test
// CHECK: ret
//
// OUTPUT: 100 200 100 0
// OUTPUT: 7 -7
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void add(int* at, int x) {
    *at = *at + x;
}

__attribute__((noinline)) int told(int* at, int c) {
    add(at, c == 0 ? 5 : 10);
    if (c == 0) {
        return 100;
    }
    return 200;
}

// The same with a comparison of two values, on both sides of two calls.
__attribute__((noinline)) int twice(int* at, long a, long b) {
    add(at, a < b ? 1 : 2);
    add(at, a < b ? 3 : 4);
    return a < b ? 7 : -7;
}

int main() {
    int sum = 0;
    int a = told(&sum, 0);
    int b = told(&sum, 1);
    // The sum is zero again, so the flags of the addition say the opposite.
    sum = -5;
    int c = told(&sum, 0);
    printf("%d %d %d %d\n", a, b, c, sum);
    int d = twice(&sum, 1, 2);
    int e = twice(&sum, 2, 1);
    printf("%d %d\n", d, e);
    return 0;
}
