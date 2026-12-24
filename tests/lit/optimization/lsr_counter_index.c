// `out[i + j]` over `j` is a fixed address plus the counter, where the counter stays anyway.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 2278873088
// OUTPUT: 3448049322
// OUTPUT: 1840270076
// OUTPUT: 3892691892
// OUTPUT: 3157569423
// OUTPUT: 1777091917
// OUTPUT: 1893448620
// OUTPUT: 1353861482
// OUTPUT: 2062932414
// OUTPUT: 789656698
// OUTPUT: 2335691674
// OUTPUT: 263880800
// OUTPUT: 1021969423
// OUTPUT: 2467768295
// OUTPUT: 2459088170
// OUTPUT: 3148707098
// OUTPUT: 48886
// OUTPUT: 57890
// OUTPUT: 25962
// OUTPUT: 87886
// OUTPUT: 95891
// OUTPUT: 37962
// OUTPUT: 126886
// OUTPUT: 139886
// EXIT: 0

extern int printf(char* fmt, ...);

// The inner loop steps its counter and no pointer.
// CHECK-LABEL: # multiply
// CHECK: imul
// CHECK-NOT: lea {{.*}}+0x4]
// CHECK: shr
// CHECK: ret
__attribute__((noinline)) void multiply(unsigned int* out, unsigned int* a, unsigned int* b, int n) {
    for (int i = 0; i < n; i = i + 1) {
        unsigned long carry = 0;
        unsigned long digit = a[i];
        for (int j = 0; j < n; j = j + 1) {
            unsigned long t = digit * b[j] + out[i + j] + carry;
            out[i + j] = (unsigned int)t;
            carry = t >> 32;
        }
        out[i + n] = (unsigned int)carry;
    }
}

// The counter starts at 3, which goes in the displacement.
__attribute__((noinline)) long from_three(int* a, long* b, int row, int n) {
    long sum = 0;
    for (int j = 3; j < n; j = j + 1) {
        if (a[row * 8 + j] > j) {
            sum = sum * 3 + b[row + j] - j;
        }
    }
    return sum;
}

int main(void) {
    unsigned int a[8];
    unsigned int b[8];
    unsigned int out[16];
    int grid[64];
    long wide[16];
    for (int i = 0; i < 8; i = i + 1) {
        a[i] = 4000000000u - i * 77777777;
        b[i] = 3999999999u - i * 12345678;
    }
    for (int i = 0; i < 16; i = i + 1) {
        out[i] = 0;
        wide[i] = i * 1000 - 5;
    }
    for (int i = 0; i < 64; i = i + 1) {
        grid[i] = i * 7 % 13;
    }
    multiply(&out[0], &a[0], &b[0], 8);
    for (int i = 0; i < 16; i = i + 1) {
        printf("%u\n", out[i]);
    }
    for (int row = 0; row < 8; row = row + 1) {
        printf("%ld\n", from_three(&grid[0], &wide[0], row, 8));
    }
    return 0;
}
