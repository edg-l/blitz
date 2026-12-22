// Outer-loop vectorization: a loop over `j` whose body holds a loop over `k`
// runs four `j` at a time. In `main`'s product, `a[i*12 + k]` is the same for every
// `j` (one scalar load, splatted), `b[k*12 + j]` steps with `j` (a vector
// load), and `sum` is a vector the inner loop carries. `triangle`'s inner
// loop runs `j` times, so the lanes would leave it at different times: it
// stays scalar. `scatter` stores inside the inner loop, which the vector nest
// would reorder across `j`: it stays scalar too. The arrays are `main`'s own,
// since behind three pointer parameters the loads may read what the stores
// write, and the nest is refused.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # triangle
// CHECK-NOT: pmuludq
// CHECK-LABEL: # scatter
// CHECK-NOT: movdqu
// CHECK-LABEL: # main
// CHECK: pmuludq
// OUTPUT: 387792
// OUTPUT: 443688
// OUTPUT: 601240
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void triangle(int* a, int* c) {
    for (int j = 0; j < 12; j = j + 1) {
        int sum = 0;
        for (int k = 0; k < j; k = k + 1) {
            sum = sum + a[k] * 3;
        }
        c[j] = sum;
    }
}

__attribute__((noinline)) void scatter(int* a, int* c) {
    for (int j = 0; j < 12; j = j + 1) {
        for (int k = 0; k < 4; k = k + 1) {
            c[k * 12 + j] = a[k] + j;
        }
    }
}

int main(int argc, char** argv) {
    int a[144];
    int b[144];
    int c[144];
    for (int i = 0; i < 144; i = i + 1) {
        a[i] = (i * 7 + argc) & 63;
        b[i] = (i * 5 + 1) & 31;
        c[i] = 0;
    }
    for (int i = 0; i < 12; i = i + 1) {
        for (int j = 0; j < 12; j = j + 1) {
            int sum = 0;
            for (int k = 0; k < 12; k = k + 1) {
                sum = sum + a[i * 12 + k] * b[k * 12 + j];
            }
            c[i * 12 + j] = sum & 65535;
        }
    }
    int h = 0;
    for (int i = 0; i < 144; i = i + 1) {
        h = (h * 31 + c[i]) & 1048575;
    }
    printf("%d\n", h);
    triangle(a, c);
    h = 0;
    for (int i = 0; i < 12; i = i + 1) {
        h = (h * 31 + c[i]) & 1048575;
    }
    printf("%d\n", h);
    scatter(a, c);
    h = 0;
    for (int i = 0; i < 48; i = i + 1) {
        h = (h * 31 + c[i]) & 1048575;
    }
    printf("%d\n", h);
    return 0;
}
