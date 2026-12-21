// The arm laid out of line ends in its own copy of the return instead of a jump
// back to the other arm's. The arms compute more than if-conversion would run
// on both paths, so the branch stays.

// RUN: %tinyc %s --emit-asm 2>&1
// EXIT: 0
// OUTPUT: 7 13

extern int printf(char* fmt, ...);

// CHECK-LABEL: # pick
// CHECK: jg
// CHECK: ret
// CHECK-NOT: jmp
// CHECK: ret
// CHECK-LABEL: # main
__attribute__((noinline))
int pick(int a, int b, int c) {
    int t = (a * 3 + b) & 1023;
    if (t > c) {
        t = (t - c) ^ (c >> 1);
    } else {
        t = t + c;
    }
    return t & 511;
}

int main(int argc, char** argv) {
    printf("%d %d\n", pick(3, 1, 5), pick(1, 1, 9));
    return 0;
}
