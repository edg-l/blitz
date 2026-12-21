// `if (bit) n = n + 1` on a data-dependent bit is a `cmov`, not a branch that
// mispredicts half the time: one cheap add is within if-conversion's
// speculation budget, and a value both arms pass costs nothing.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 50

extern int printf(char* fmt, ...);

__attribute__((noinline)) int odd_steps(unsigned int h, int n) {
    int odd = 0;
    for (int i = 0; i < n; i = i + 1) {
        h = h * 16777619 + 7;
        if ((h & 1) != 0) {
            odd = odd + 1;
        }
    }
    return odd;
}

int main(int argc, char** argv) {
    printf("%d\n", odd_steps((unsigned int)argc * 2654435761u, 100));
    return 0;
}

// CHECK-LABEL: # odd_steps
// CHECK: cmov
// CHECK-LABEL: # main
