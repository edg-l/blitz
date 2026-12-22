// A vector loop of constant length does four vectors per test of its counter. The copies
// share one extended counter and one `i * 7`, and differ by a constant in each.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 10060 2052 15 335 264 67
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # fill
// CHECK: pslld {{.*}},0x3
// CHECK: psubd
// CHECK: +0x10],xmm
// CHECK: +0x20],xmm
// CHECK: +0x30],xmm
__attribute__((noinline)) void fill(int* a, int seed) {
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (i * 7 + seed) & 255;
    }
}

// Six vectors, which two copies divide and four do not.
// CHECK-LABEL: # six
// CHECK: movdqu {{.*}}+0x10]
// CHECK-NOT: +0x20]
// CHECK: ret
__attribute__((noinline)) int six(int* a) {
    int sum = 0;
    for (int i = 0; i < 24; i = i + 1) {
        sum = sum + a[i];
    }
    return sum;
}

// A copy adds what it loaded before the later ones load. With every load first, the
// loaded vectors would push the constants out of the registers.
// CHECK-LABEL: # three_totals
// CHECK-NOT: [rsp
// CHECK: ret
__attribute__((noinline)) int three_totals(int* a) {
    int low = 0;
    int high = 0;
    int odd = 0;
    for (int i = 0; i < 64; i = i + 1) {
        int v = a[i];
        if (v < 50) {
            low = low + v;
        }
        if (v > 200) {
            high = high + v;
        }
        odd = odd + (v & 1);
    }
    return low * 3 + high * 5 + odd;
}

// Counting down, and a length no whole number of vectors covers.
__attribute__((noinline)) void down(int* a) {
    for (int i = 66; i > 0; i = i - 1) {
        a[i] = a[i] + i * 3;
    }
}

// CHECK-LABEL: # main
int main(int argc, char** argv) {
    int a[68];
    for (int i = 0; i < 68; i = i + 1) {
        a[i] = i * argc;
    }
    fill(a, argc + 4);
    int x = three_totals(a);
    int y = six(a);
    down(a);
    printf("%d %d %d %d %d %d\n", x, y, a[1], a[33], a[66], a[67]);
    return 0;
}
