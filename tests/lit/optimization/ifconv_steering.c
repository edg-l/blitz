// A value that steers a loop is not speculated into a `cmov`.
//
// `i = 256` against `i = i + 1` is within if-conversion's speculation budget,
// but `i` is the loop's exit test: as a branch the predictor runs ahead of it,
// as a `cmov` every iteration's compare waits on the select. That cost
// `byte_copy` 40% of its cycles, so the conversion is refused and the loop
// keeps its branch. A value that steers nothing, like `hash_mix`'s counter in
// `ifconv_counter.c`, is still converted.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s

extern int printf(char* fmt, ...);

__attribute__((noinline)) int first_diff(unsigned char* a, unsigned char* b) {
    int first = 256;
    int i = 0;
    while (i < 256) {
        if (a[i] != b[i]) {
            first = i;
            i = 256;
        } else {
            i = i + 1;
        }
    }
    return first;
}

int main(int argc, char** argv) {
    unsigned char a[256];
    unsigned char b[256];
    for (int k = 0; k < 256; k = k + 1) {
        a[k] = k;
        b[k] = k + (k == 200 + argc);
    }
    printf("%d\n", first_diff(a, b));
    return 0;
}

// CHECK-LABEL: # first_diff
// CHECK-NOT: cmov
// CHECK-LABEL: # main
// OUTPUT: 201
// EXIT: 0
