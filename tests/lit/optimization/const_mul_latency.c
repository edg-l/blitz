// A multiply by 7 is `imul` (3 cycles) or `mov; shl; sub` (2 cycles, two more
// instructions). A loop whose rounds are chained through the product takes the short
// form. A loop with more arithmetic than the units can start keeps `imul`.

// RUN: %tinyc %s --emit-asm -O1 | %blitztest %s
// OUTPUT: 1025969
// OUTPUT: 27487
// OUTPUT: 123
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # chain
// CHECK-NOT: imul
// CHECK: shl    {{[a-z0-9]+}},0x3
// CHECK: sub
__attribute__((noinline)) int chain(int h, int n) {
    for (int i = 0; i < n; i = i + 1) {
        h = ((h ^ i) * 7) & 1048575;
    }
    return h;
}

// CHECK-LABEL: # wide
// CHECK-COUNT-8: imul   {{[a-z0-9]+}},{{[a-z0-9]+}},0x7
__attribute__((noinline)) int wide(int n) {
    int a = 1;
    int b = 2;
    int c = 3;
    int e = 4;
    int f = 5;
    int g = 6;
    int h = 7;
    int m = 8;
    for (int i = 0; i < n; i = i + 1) {
        a = (a + ((b ^ i) * 7)) & 65535;
        b = (b + ((c ^ i) * 7)) & 65535;
        c = (c + ((e ^ i) * 7)) & 65535;
        e = (e + ((f ^ i) * 7)) & 65535;
        f = (f + ((g ^ i) * 7)) & 65535;
        g = (g + ((h ^ i) * 7)) & 65535;
        h = (h + ((m ^ i) * 7)) & 65535;
        m = (m + ((a ^ i) * 7)) & 65535;
    }
    return a ^ b ^ c ^ e ^ f ^ g ^ h ^ m;
}

// One `lea` does it, whatever the loop waits on.
// CHECK-LABEL: # times3
// CHECK-NOT: imul
// CHECK: lea    {{[a-z0-9]+}},{{\[[a-z0-9]+\+[a-z0-9]+\*2\]}}
// CHECK: ret
__attribute__((noinline)) int times3(int a, int b) {
    return ((a ^ b) + (b & 15)) * 3;
}

int main(int argc, char** argv) {
    printf("%d\n", chain(argc, 1000));
    printf("%d\n", wide(argc * 100));
    printf("%d\n", times3(argc + 40, 9));
    return 0;
}
