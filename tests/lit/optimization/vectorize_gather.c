// A stride no shuffle covers is read a lane at a time, straight into vector registers.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 0 48 501 1845 4566 9150 16083 25851 19856 3882 228
// OUTPUT: 2 -4294967311,37 137438953952,122 279172875215,257 420906796478,442 562640717741,677 704374639004,962 846108560267,1297 987842481530,1682 1129576402793,2117 1271310324056,2602 1413044245319,3137 1554778166582,
// OUTPUT: 1696 1 361
// OUTPUT: 680 752 848
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # thirds
// CHECK: movss  xmm
// CHECK: punpckldq
// CHECK: punpcklqdq
// CHECK: paddd
// CHECK: ret
__attribute__((noinline)) int thirds(int* a, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 3) {
        sum = sum + a[i];
    }
    return sum;
}

// Every fourth element comes out of whole vectors. The last iteration is the scalar
// loop's, since a whole vector there would read past the array.
// CHECK-LABEL: # fourths
// CHECK-NOT: punpckldq
// CHECK: shufps
// CHECK: ret
__attribute__((noinline)) int fourths(int* a) {
    int sum = 0;
    for (int i = 0; i < 61; i = i + 4) {
        sum = sum + a[i];
    }
    return sum;
}

// CHECK-LABEL: # wide
// CHECK: movsd  xmm
// CHECK: punpcklqdq
// CHECK: paddq
// CHECK: ret
__attribute__((noinline)) long wide(long* a, int n) {
    long sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        sum = sum + a[i * 5 + 2];
    }
    return sum;
}

// The lanes stay in order, and a 64-bit one keeps its upper half.
// CHECK-LABEL: # pick
// CHECK: punpckldq
// CHECK: movsd  xmm
// CHECK: ret
__attribute__((noinline)) void pick(int k) {
    int a[64];
    long b[64];
    int out[12];
    long far[12];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = i * i + k;
        b[i] = (i * 11 - k) * 4294967311;
    }
    for (int i = 0; i < 12; i = i + 1) {
        out[i] = a[i * 5 + 1];
    }
    for (int i = 0; i < 12; i = i + 1) {
        far[i] = b[i * 3];
    }
    for (int i = 0; i < 12; i = i + 1) {
        printf("%d %ld,", out[i], far[i]);
    }
    printf("\n");
}

// A store of the same array one iteration ahead: a gather would read it too early.
// CHECK-LABEL: # chained
// CHECK-NOT: punpckldq
// CHECK: ret
__attribute__((noinline)) int chained(int* a) {
    int sum = 0;
    for (int i = 0; i < 48; i = i + 3) {
        sum = sum + a[i];
        a[i + 3] = (a[i] + i) & 1023;
    }
    return sum;
}

// Down a column, the loop around it reads whole rows and needs no gather.
// CHECK-LABEL: # columns
// CHECK-NOT: punpckldq
// CHECK: paddd
// CHECK: ret
__attribute__((noinline)) void columns(int* out) {
    int m[64];
    for (int i = 0; i < 64; i = i + 1) {
        m[i] = i * 3 + out[0];
    }
    for (int c = 0; c < 8; c = c + 1) {
        int sum = 0;
        for (int r = 0; r < 8; r = r + 1) {
            sum = sum + m[r * 8 + c];
        }
        out[c] = sum;
    }
}

// CHECK-LABEL: # main
int main(int argc, char** argv) {
    int a[64];
    long b[64];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = i * i + argc;
        b[i] = i * 11 - argc;
    }
    for (int n = 0; n < 64; n = n + 9) {
        printf("%d ", thirds(a, n));
    }
    printf("%d %d %d\n", fourths(a), (int)wide(b, 12), (int)wide(b, 3));
    pick(argc);
    int c = chained(a);
    printf("%d %d %d\n", c, a[3], a[48]);
    columns(a);
    printf("%d %d %d\n", a[0], a[3], a[7]);
    return 0;
}
