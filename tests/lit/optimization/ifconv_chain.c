// A branch that steers only other branches of its kind becomes a choice of values.
//
// Each round of `bits` tests a bit of what the round before chose. The branches go
// together: judged one at a time, each would be kept for the sake of the next.
// `collatz` chooses a value its loop's exit tests, a branch that stays, and keeps its own.

// PASSES: -linear-loop
// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 1996959894 0
// OUTPUT: 2439277719 17
// OUTPUT: 1742555852 111
// OUTPUT: 2932959818 8
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # bits
// CHECK-NOT: jne
// CHECK-NOT: je
// CHECK: cmov
// CHECK: ret
__attribute__((noinline)) unsigned int bits(unsigned int c) {
    for (int k = 0; k < 8; k = k + 1) {
        if (c & 1) {
            c = (c >> 1) ^ 3988292384u;
        } else {
            c = c >> 1;
        }
    }
    return c;
}

// CHECK-LABEL: # collatz
// CHECK-NOT: cmov
// CHECK: ret
__attribute__((noinline)) int collatz(int n) {
    int steps = 0;
    while (n != 1) {
        if (n & 1) {
            n = n * 3 + 1;
        } else {
            n = n >> 1;
        }
        steps = steps + 1;
    }
    return steps;
}

int main(int argc, char** argv) {
    for (int i = 0; i < 4; i = i + 1) {
        printf("%u %d\n", bits(i * 77 + argc), collatz(i * 13 + argc));
    }
    return 0;
}
