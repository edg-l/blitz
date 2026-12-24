// An array of 16 bytes or more starts at a multiple of 16 on the stack, whatever is kept
// beside it (System V ABI, section 3.1.2).
//
// RUN: %tinyc %s -o %t
// OUTPUT: 1
// OUTPUT: 39
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) long low_bits(char* a, int* b, long* c, char* d, int n) {
    a[n] = 1;
    b[n] = 2;
    c[n] = 3;
    d[n] = 4;
    return ((long)a | (long)b | (long)c) & 15;
}

__attribute__((noinline)) long leaf(int n) {
    char small[3];
    int a[8];
    small[n] = 1;
    a[n] = 2;
    a[n + 1] = small[n];
    return ((long)&a[0] & 15) * 100 + a[1];
}

__attribute__((noinline)) long around(long x, long y, long z, int n) {
    char a[17];
    char odd[3];
    int b[4];
    long c[3];
    long before = x * y + z;
    long bits = low_bits(&a[0], &b[0], &c[0], &odd[0], n);
    return bits * 1000 + before % 100 + a[n] + b[n] + c[n] + odd[n] + x + y + z;
}

int main(void) {
    printf("%ld\n", leaf(0));
    printf("%ld\n", around(3, 4, 5, 2));
    return 0;
}
