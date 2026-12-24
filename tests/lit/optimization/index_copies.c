// An index that is known to be small and positive costs no instruction of its own.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: -1221097256
// OUTPUT: 48
// OUTPUT: 3
// OUTPUT: 7
// OUTPUT: 10
// OUTPUT: 13
// OUTPUT: 18
// OUTPUT: 21
// OUTPUT: 22
// OUTPUT: 24
// EXIT: 0

extern int printf(char* fmt, ...);

// `b` is in 0..=40 whichever way it comes, and the counter is never negative.
// CHECK-LABEL: # count
// CHECK-NOT: movsxd
// CHECK: and {{ *}}{{[a-z0-9]+}},0x3f
// CHECK-NOT: movsxd
// CHECK: ret
__attribute__((noinline)) void count(int* vals, int* hist, int n) {
    for (int i = 0; i < n; i = i + 1) {
        int b = (vals[i] >> 3) & 63;
        if (b > 40) {
            b = b - 40;
        }
        hist[b] = hist[b] + 1;
    }
}

// Here `b - 50` can be negative, and the extension has to stay.
// CHECK-LABEL: # count_from
// CHECK: movsxd
// CHECK: ret
__attribute__((noinline)) int count_from(int* mid, int x) {
    int b = x & 63;
    if (b > 40) {
        b = b - 50;
    }
    return mid[b];
}

int main(void) {
    int vals[100];
    int hist[64];
    for (int i = 0; i < 100; i = i + 1) {
        vals[i] = i * 37 - 1000;
    }
    for (int i = 0; i < 64; i = i + 1) {
        hist[i] = i;
    }
    count(&vals[0], &hist[0], 100);
    int sum = 0;
    for (int i = 0; i < 64; i = i + 1) {
        sum = sum * 3 + hist[i];
    }
    printf("%d\n", sum);
    for (int x = 38; x < 64; x = x + 3) {
        printf("%d\n", count_from(&hist[10], x));
    }
    return 0;
}
