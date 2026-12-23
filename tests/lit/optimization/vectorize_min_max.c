// The largest and the smallest element, four at a time: a compare makes a mask of the
// lanes that beat the total, and the total takes those.
//
// `largest` and `lowest` are the shapes the asm checks read. The rest are where lanes and
// one element at a time could part company: unsigned order, a start no element beats, ends
// of the type, a condition written the other way round, a choice among three, a largest
// under a second condition, and two that must stay scalar, a position beside the largest
// and a largest that is masked.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: -100 100
// OUTPUT: 5 4000000000
// OUTPUT: 0 -5
// OUTPUT: 0 0
// OUTPUT: 37 -90
// OUTPUT: 4026531840 0
// OUTPUT: 60 37
// OUTPUT: 7 36
// OUTPUT: 37 -90
// OUTPUT: 4227858432 0
// OUTPUT: 60 37
// OUTPUT: 7 36
// OUTPUT: 37 -90
// OUTPUT: 4227858432 0
// OUTPUT: 60 37
// OUTPUT: 7 36
// OUTPUT: 1000 -1000
// OUTPUT: 2147483647 -2147483648
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # largest
// CHECK: pcmpgtd
// CHECK: pand
// CHECK: ret
__attribute__((noinline)) int largest(int* v, int n, int best) {
    for (int i = 0; i < n; i = i + 1) {
        if (v[i] > best) {
            best = v[i];
        }
    }
    return best;
}

// CHECK-LABEL: # lowest
// CHECK: pcmpgtd
// CHECK: pand
// CHECK: ret
__attribute__((noinline)) int lowest(int* v, int n, int best) {
    for (int i = 0; i < n; i = i + 1) {
        best = best <= v[i] ? best : v[i];
    }
    return best;
}

__attribute__((noinline)) unsigned int largest_unsigned(unsigned int* v, int n, unsigned int best) {
    for (int i = 0; i < n; i = i + 1) {
        best = v[i] >= best ? v[i] : best;
    }
    return best;
}

__attribute__((noinline)) unsigned int lowest_unsigned(unsigned int* v, int n, unsigned int best) {
    for (int i = 0; i < n; i = i + 1) {
        best = best < v[i] ? best : v[i];
    }
    return best;
}

// CHECK-LABEL: # of_two
// CHECK: pcmpgtd
// CHECK: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int of_two(int* v, int* w, int n) {
    int best = 0;
    for (int i = 0; i < n; i = i + 1) {
        best = v[i] > best ? v[i] : best;
        best = w[i] > best ? w[i] : best;
    }
    return best;
}

// CHECK-LABEL: # some
// CHECK: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int some(int* v, int* w, int n) {
    int best = 0 - 5;
    for (int i = 0; i < n; i = i + 1) {
        int x = v[i];
        if (w[i] < 0) {
            best = x > best ? x : best;
        }
    }
    return best;
}

// CHECK-LABEL: # position
// CHECK-NOT: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int position(int* v, int n) {
    int best = v[0];
    int at = 0;
    for (int i = 1; i < n; i = i + 1) {
        if (v[i] > best) {
            best = v[i];
            at = i;
        }
    }
    return at;
}

// CHECK-LABEL: # masked
// CHECK-NOT: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int masked(int* v, int n) {
    int best = 0;
    for (int i = 0; i < n; i = i + 1) {
        best = (v[i] > best ? v[i] : best) & 1020;
    }
    return best;
}

int main(int argc, char** argv) {
    int v[40];
    int w[40];
    unsigned int u[40];
    for (int i = 0; i < 40; i = i + 1) {
        v[i] = (i * 73 & 127) - 90;
        w[i] = 60 - (i * 29 & 127);
        u[i] = (unsigned int)(i * 37 & 63) * 67108864;
    }
    for (int n = 0; n < 40; n = n + 13) {
        printf("%d %d\n", largest(v, n, 0 - 100), lowest(v, n, 100));
        printf("%u %u\n", largest_unsigned(u, n, 5), lowest_unsigned(u, n, 4000000000));
        printf("%d %d\n", of_two(v, w, n), some(v, w, n));
        printf("%d %d\n", position(v, n), masked(v, n));
    }
    printf("%d %d\n", largest(v, 40, 1000), lowest(v, 40, 0 - 1000));
    v[22] = 2147483647;
    v[31] = 0 - 2147483647 - 1;
    printf("%d %d\n", largest(v, 40, 0), lowest(v, 40, 0));
    return 0;
}
