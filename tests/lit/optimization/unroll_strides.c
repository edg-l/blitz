// A few rounds over an array at a stride that is the round's number become one loop per
// round, each with a stride the compiler knows. The first two are then summed four
// elements at a time.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 67325 2992 3185
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # rounds
// CHECK: paddd
// CHECK: paddd
// CHECK: ret
__attribute__((noinline)) int rounds(int* a) {
    int total = 0;
    int stride = 1;
    while (stride < 5) {
        for (int i = 0; i < 64; i = i + stride) {
            total = total + a[i];
        }
        stride = stride + 1;
    }
    return total * 10 + stride;
}

// Multiplied by the round's number instead of stepped by it, counting down.
// CHECK-LABEL: # scaled
// CHECK: paddd
// CHECK: ret
__attribute__((noinline)) int scaled(int* a) {
    int total = 0;
    for (int g = 3; g > 0; g = g - 1) {
        for (int i = 0; i < 20; i = i + 1) {
            total = total + a[i * g];
        }
    }
    return total;
}

// A loop that may leave early is left as it is.
// CHECK-LABEL: # leaves
// CHECK-NOT: paddd
// CHECK: ret
__attribute__((noinline)) int leaves(int* a) {
    int total = 0;
    for (int stride = 1; stride < 5; stride = stride + 1) {
        for (int i = 0; i < 64; i = i + stride) {
            total = total + a[i];
        }
        if (total > 3000) {
            break;
        }
    }
    return total;
}

// CHECK-LABEL: # main
int main(int argc, char** argv) {
    int a[64];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (i * 37) % 101;
    }
    printf("%d %d %d\n", rounds(a), scaled(a), leaves(a));
    return 0;
}
