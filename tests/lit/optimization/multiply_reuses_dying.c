// A product takes the register of whichever factor is not needed again: in both loops
// `k` lives on and the element does not, so neither round copies anything first.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: -68711049161 526348563
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # left
// CHECK: imul
// CHECK-NOT: mov {{[a-z0-9]+}},{{[a-z0-9]+}}
// CHECK: xor
// CHECK: ret
__attribute__((noinline)) long left(long* v, int n, long k) {
    long h = 7;
    for (int i = 0; i < n; i = i + 1) {
        h = h ^ (k * v[i]);
    }
    return h;
}

// CHECK-LABEL: # right
// CHECK: imul
// CHECK-NOT: mov {{[a-z0-9]+}},{{[a-z0-9]+}}
// CHECK: xor
// CHECK: ret
__attribute__((noinline)) long right(long* v, int n, long k) {
    long h = 7;
    for (int i = 0; i < n; i = i + 1) {
        h = h ^ (v[i] * k);
    }
    return h;
}

int main(int argc, char** argv) {
    long v[8];
    for (int i = 0; i < 8; i = i + 1) {
        v[i] = i * 1000003 - argc;
    }
    printf("%ld %ld\n", left(v, 8, 12345), right(v, 7, 0 - 77));
    return 0;
}
