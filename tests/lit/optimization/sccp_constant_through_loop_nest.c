// A constant carried unchanged through a loop nest is a constant inside it.
//
// SSA construction threads `n` through every enclosing header as a block
// parameter, each fed by the others on its back edge, so no single parameter is
// `phi(k, itself)`. The optimistic meet proves the whole cycle is 24, so each
// bound is an immediate and no register holds 24 for a multiply to read.
//
// PASSES: -vectorize
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 128

int printf(char *fmt, ...);

int main(int argc, char** argv) {
    int a[576];
    int b[576];
    for (int i = 0; i < 576; i = i + 1) {
        a[i] = (i + argc) & 31;
        b[i] = (i * 3 + argc) & 31;
    }
    int n = 24;
    int t = 0;
    for (int i = 0; i < n; i = i + 1) {
        for (int j = 0; j < n; j = j + 1) {
            int sum = 0;
            for (int k = 0; k < n; k = k + 1) {
                sum = sum + a[i * n + k] * b[k * n + j];
            }
            t = (t + sum) & 65535;
        }
    }
    printf("%d\n", t & 255);
    return 0;
}

// CHECK-LABEL: # main
// CHECK-NOT: mov{{ +}}{{[a-z0-9]+}},0x18
// CHECK: cmp{{ +}}{{[a-z0-9]+}},0x18
// CHECK-NOT: mov{{ +}}{{[a-z0-9]+}},0x18
// CHECK: ret
