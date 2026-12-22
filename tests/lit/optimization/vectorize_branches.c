// `if`s that choose what a total adds, done four elements at a time: every lane
// computes both sides and a compare mask picks. The branches stay in the scalar loop,
// which runs the elements past the last whole vector.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 2088 52 596 54033 105
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # above
// CHECK: pcmpgtd
// CHECK: pand
// CHECK: paddd
__attribute__((noinline)) int above(int* a, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        int v = a[i];
        if (v > 10) {
            sum = sum + v * 3 + i;
        }
    }
    return sum;
}

// A side that is zero where the mask is set is one instruction.
// CHECK-LABEL: # below
// CHECK: pandn
__attribute__((noinline)) int below(int* a, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        int v = a[i];
        if (v > 10) {
            sum = sum + 0;
        } else {
            sum = sum - v * 5 - i;
        }
    }
    return sum;
}

// The two tests share the arm that does nothing.
// CHECK-LABEL: # within
// CHECK: pcmpgtd
// CHECK: pcmpgtd
__attribute__((noinline)) int within(int* a, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        int v = a[i];
        if (v > -5 && v < 20) {
            sum = sum + v * 3 + i;
        }
    }
    return sum;
}

// Bytes are compared as bytes, sixteen at a time. SSE2 orders them signed, so the top
// bits are flipped first.
// CHECK-LABEL: # threshold
// CHECK: pxor
// CHECK: pcmpgtb
__attribute__((noinline)) void threshold(unsigned char* to, unsigned char* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        int v = from[i];
        to[i] = v > 128 ? 255 : v;
    }
}

// The arm and the second test read again what the first test read.
// CHECK-LABEL: # again
// CHECK: pcmpgtd
// CHECK: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int again(int* a, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        if (a[i] > -5 && a[i] < 20) {
            sum = sum + a[i];
        }
    }
    return sum;
}

// A store under a branch is one not every lane makes.
// CHECK-LABEL: # some
// CHECK-NOT: pcmpgtd
__attribute__((noinline)) void some(int* to, int* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        if (from[i] > 10) {
            to[i] = 1;
        }
    }
}

// CHECK-LABEL: # main
int main(int argc, char** argv) {
    int a[39];
    int b[39];
    unsigned char c[39];
    unsigned char d[39];
    for (int i = 0; i < 39; i = i + 1) {
        a[i] = (i * 29) % 64 - 20;
        b[i] = 0;
        c[i] = i * 37;
        d[i] = 0;
    }
    threshold(d, c, 39);
    some(b, a, 39);
    int check = 0;
    for (int i = 0; i < 39; i = i + 1) {
        check = (check * 7 + d[i] + b[i]) & 65535;
    }
    printf("%d %d %d %d %d\n", above(a, 39), below(a, 39), within(a, 39), check, again(a, 39));
    return 0;
}
