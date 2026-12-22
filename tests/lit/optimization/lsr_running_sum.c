// A multiple of the loop counter that is a value rather than an address,
// carried as a running sum: `i * 7` becomes a header parameter stepping by 7.
//
// `sum` is the shape the asm checks read. The rest are where a step and a
// multiply could part company: a product past 32 bits, a counter that steps
// down, a 64-bit counter, two back edges, a multiple read after the loop, a
// loop left early, and a multiplier whose step itself does not fit 32 bits.
// The unsigned masks keep every signed result defined.

// PASSES: -vectorize
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # sum
// CHECK-NOT: imul
// CHECK-NOT: shl
// CHECK: add    {{[a-z0-9]+}},0x7
// CHECK-LABEL: # wraps
// OUTPUT: 11866
// OUTPUT: 4220870157
// OUTPUT: 27516
// OUTPUT: 3705000004281
// OUTPUT: 32212
// OUTPUT: 2008
// OUTPUT: 0
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int sum(int n) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        s = s + ((i * 7) & 255);
    }
    return s;
}

__attribute__((noinline)) unsigned int wraps(unsigned int n) {
    unsigned int s = 0;
    for (unsigned int i = 1; i < n; i = i + 3) {
        s = s ^ (i * 1103515245);
    }
    return s;
}

__attribute__((noinline)) int down(int n) {
    int s = 0;
    for (int i = n; i > 0; i = i - 2) {
        s = s + ((i * 11) ^ i);
    }
    return s;
}

__attribute__((noinline)) long wide(long n) {
    long s = 0;
    for (long i = 5; i < n; i = i + 1) {
        s = s + ((i * 6000000007) >> 3);
    }
    return s;
}

__attribute__((noinline)) int two_latches(int n) {
    int s = 0;
    int i = 0;
    while (i < n) {
        if ((i * 13) & 4) {
            s = s + 1;
            i = i + 1;
            continue;
        }
        s = s + (i * 13);
        i = i + 1;
    }
    return s;
}

__attribute__((noinline)) int after(int n) {
    int s = 0;
    int i = 0;
    while (i < n) {
        s = s ^ (i * 19);
        if (s == 57) {
            break;
        }
        i = i + 1;
    }
    return s + i * 19;
}

int main(int argc, char** argv) {
    int n = 99 + argc;
    printf("%d\n", sum(n));
    printf("%u\n", wraps(n));
    printf("%d\n", down(n));
    printf("%ld\n", wide(n));
    printf("%d\n", two_latches(n));
    printf("%d\n", after(n));
    printf("%d\n", after(argc - 1));
    return 0;
}
