// A 64-bit counter is a counter to every loop pass. `i + 1` widens its `1`,
// and the constant has to be one where strength reduction and the vectorizer
// read the step.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # fill
// CHECK: movdqu
// CHECK-LABEL: # multiple
// CHECK-NOT: shl
// CHECK: lea    {{[a-z0-9]+}},[{{[a-z0-9]+}}+0x7]
// CHECK-LABEL: # main
// OUTPUT: 2272
// OUTPUT: 37616
// OUTPUT: 4294967295 -1 255
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int fill(int* a, int x) {
    for (long i = 0; i < 64; i = i + 1) {
        a[i] = a[i] + x;
    }
    return a[63];
}

__attribute__((noinline)) long multiple(long n) {
    long s = 0;
    for (long i = 0; i < n; i = i + 1) {
        s = s ^ (i * 7);
        s = s + (i * 7);
    }
    return s;
}

int main(int argc, char** argv) {
    int a[64];
    int s = 0;
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = i;
    }
    fill(a, argc * 4);
    for (int i = 0; i < 64; i = i + 1) {
        s = s + a[i];
    }
    printf("%d\n", s);
    printf("%ld\n", multiple(99 + argc));
    printf("%ld %ld %d\n", (long)(unsigned int)(-1), (long)(-1), (int)(unsigned char)(-1));
    return 0;
}
