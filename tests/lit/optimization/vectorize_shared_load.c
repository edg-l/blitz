// Two vectors a round share a load: what one reads a vector ahead is what the next starts
// with. The loops after the wide one go on from its pointers.
//
// A store between the two reads takes the sharing away. `ahead` is called with the arrays
// one and two vectors apart, where the second read has to see what the first vector stored,
// and with them far enough apart for the wide loop.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 1.0000
// OUTPUT: 1.0000
// OUTPUT: 1.0006
// OUTPUT: 12.3027
// OUTPUT: 11777003
// OUTPUT: 4325 11719792
// OUTPUT: 5984524
// OUTPUT: 12766927
// OUTPUT: 12696942
// OUTPUT: 2439331
// OUTPUT: 2885516
// OUTPUT: 2682 9350111
// OUTPUT: 13790053
// EXIT: 0
//
// Three loads a round, not four, and nothing computed between the loops but the bound.
// CHECK-LABEL: # apart
// CHECK: movdqu {{xmm[0-9]+}},XMMWORD PTR
// CHECK: movdqu {{xmm[0-9]+}},XMMWORD PTR
// CHECK: movdqu XMMWORD PTR
// CHECK: movdqu {{xmm[0-9]+}},XMMWORD PTR
// CHECK-NEXT: addpd
// CHECK: add    {{[a-z0-9]+}},0x4
// CHECK-NOT: cmovb
// CHECK: add    {{[a-z0-9]+}},0x2
// CHECK-LABEL: # ahead

extern int printf(char* fmt, ...);

__attribute__((noinline)) void apart(double* to, double* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        to[i] = from[i] + from[i + 2];
    }
}

__attribute__((noinline)) void ahead(int* to, int* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        to[i] = from[i] * 3 + from[i + 4];
    }
}

// The store comes before the second read of the next vector, in the same round.
__attribute__((noinline)) int updated(int* p, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        p[i] = p[i] + 7;
        sum = sum + p[i + 4];
    }
    return sum;
}

// The second read comes first, and the store to it before the read of the next vector. The
// other store keeps that read from being the value stored.
__attribute__((noinline)) int behind(int* p, int* other, int n) {
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        int next = p[i + 4];
        p[i] = next * 3;
        other[i] = next;
        sum = sum + p[i];
    }
    return sum;
}

// Each vector reads what the one before stored, which one pointer shows without a check.
__attribute__((noinline)) void onward(int* p, int n) {
    for (int i = 0; i < n; i = i + 1) {
        p[i + 4] = (p[i] + p[i + 4] * 3) & 4095;
    }
}

__attribute__((noinline)) void down(int* to, int* from, int n) {
    for (int i = n - 1; i >= 0; i = i - 1) {
        to[i] = from[i] - from[i + 4];
    }
}

__attribute__((noinline)) void counted(int* to, int* from) {
    for (int i = 0; i < 37; i = i + 1) {
        to[i] = from[i] ^ from[i + 4];
    }
}

// A start that is not a constant, and a counter without a sign.
__attribute__((noinline)) void between(int* to, int* from, unsigned int at, unsigned int end) {
    for (unsigned int i = at; i < end; i = i + 1) {
        to[i] = from[i] + from[i + 4] * 5;
    }
}

int digest(int* p, int n) {
    int h = 0;
    for (int i = 0; i < n; i = i + 1) {
        h = (h * 31 + p[i]) & 16777215;
    }
    return h;
}

int main(int argc, char** argv) {
    int a[96];
    int b[96];
    double x[48];
    double y[48];
    for (int n = 0; n < 40; n = n + 13) {
        for (int i = 0; i < 48; i = i + 1) {
            x[i] = (double)(i * i);
            y[i] = 0.5;
        }
        apart(y, x, n);
        double total = 0.0;
        for (int i = 0; i < 48; i = i + 1) {
            total = total * 0.5 + y[i];
        }
        printf("%.4f\n", total);
    }
    int all = 0;
    // The distance from the elements read to the elements written.
    for (int by = 0; by < 20; by = by + 1) {
        for (int i = 0; i < 96; i = i + 1) {
            a[i] = i * 5 + argc;
        }
        ahead(a + by, a + 8, 41);
        ahead(a + 20, a + by, 33);
        all = (all * 31 + digest(a, 96)) & 16777215;
    }
    printf("%d\n", all);
    for (int i = 0; i < 96; i = i + 1) {
        a[i] = i * 3 + argc;
        b[i] = 0;
    }
    int sum = updated(a, 50);
    printf("%d %d\n", sum, digest(a, 96));
    down(b, a, 43);
    printf("%d\n", digest(b, 96));
    down(a + 4, a, 43);
    printf("%d\n", digest(a, 96));
    counted(b, a);
    printf("%d\n", digest(b, 96));
    counted(a + 8, a);
    printf("%d\n", digest(a, 96));
    between(b, a, 3u, 50u);
    between(b, a, 9u, 4u);
    printf("%d\n", digest(b, 96));
    sum = behind(a, b, 50);
    printf("%d %d\n", sum, digest(a, 96));
    onward(a, 50);
    printf("%d\n", digest(a, 96));
    return 0;
}
