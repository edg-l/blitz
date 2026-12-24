// One comparison that chooses two values is made once: nothing that overwrites the
// flags, such as the step of the loop's counter, goes between the two choices. The last
// position of the largest, which `>=` finds, is not kept in lanes.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 0
// OUTPUT: 7
// OUTPUT: 7
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # best_position
// CHECK: cmp
// CHECK: cmp
// CHECK: cmov
// CHECK-NOT: cmp
// CHECK: cmov
// CHECK: ret
__attribute__((noinline)) int best_position(int* v, int n) {
    int best = v[0];
    int at = 0;
    for (int i = 1; i < n; i = i + 1) {
        if (v[i] >= best) {
            best = v[i];
            at = i;
        }
    }
    return at;
}

int main(int argc, char** argv) {
    int v[40];
    for (int i = 0; i < 40; i = i + 1) {
        v[i] = (i * 73 & 127) - 90;
    }
    for (int n = 1; n < 40; n = n + 13) {
        printf("%d\n", best_position(v, n));
    }
    return 0;
}
