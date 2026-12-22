// Which loops over one array a vector loop may run, decided by the distance
// in iterations between a load and the store that writes the same element.
// `forward` reads each element before the iteration that overwrites it, so
// four iterations at a time read the same values. `backward` reads what the
// previous iteration stored, one iteration apart, inside a four-lane window:
// it stays scalar. `window` reads what was stored four iterations before,
// exactly one window back, which a vector loop has already written.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # forward
// CHECK: movdqu
// CHECK-LABEL: # backward
// CHECK-NOT: movdqu
// CHECK-LABEL: # window
// CHECK: movdqu
// CHECK-LABEL: # main
// OUTPUT: 2136
// OUTPUT: 5676
// OUTPUT: 3456
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void forward(int* a) {
    for (int i = 0; i < 60; i = i + 1) {
        a[i] = a[i + 1] + 1;
    }
}

__attribute__((noinline)) void backward(int* a) {
    for (int i = 1; i < 61; i = i + 1) {
        a[i] = a[i - 1] + 3;
    }
}

__attribute__((noinline)) void window(int* a) {
    for (int i = 4; i < 64; i = i + 1) {
        a[i] = a[i - 4] + 7;
    }
}

int sum(int* a) {
    int total = 0;
    for (int i = 0; i < 64; i = i + 1) {
        total = total + a[i];
    }
    return total;
}

void fill(int* a, int seed) {
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = i + seed;
    }
}

int main(int argc, char** argv) {
    int a[64];
    fill(a, argc);
    forward(a);
    printf("%d\n", sum(a) - 64 * argc);
    fill(a, argc);
    backward(a);
    printf("%d\n", sum(a) - 64 * argc);
    fill(a, argc);
    window(a);
    printf("%d\n", sum(a) - 64 * argc);
    return 0;
}
