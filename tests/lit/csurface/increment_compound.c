// Increment, decrement and every compound assignment, wrapping included.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    int i = 5;
    int a = i++;
    int b = ++i;
    int c = i--;
    int d = --i;
    printf("%d %d %d %d %d\n", a, b, c, d, i);
    char ch = 127;
    ch++;
    printf("%d\n", ch);
    unsigned char uc = 255;
    uc++;
    printf("%d\n", uc);
    unsigned u = 0;
    u--;
    printf("%u\n", u);
    int arr[3];
    arr[0] = 1; arr[1] = 2; arr[2] = 3;
    int k = 0;
    arr[k++] = 10;
    printf("%d %d %d %d\n", arr[0], arr[1], arr[2], k);
    int* p = arr;
    int v = *p++;
    printf("%d %d\n", v, *p);
    double f = 1.5;
    f++;
    printf("%f\n", f);
    int x = 10;
    x += 3; printf("%d\n", x);
    x -= 5; printf("%d\n", x);
    x *= 4; printf("%d\n", x);
    x /= 3; printf("%d\n", x);
    x %= 4; printf("%d\n", x);
    x <<= 3; printf("%d\n", x);
    x >>= 1; printf("%d\n", x);
    x &= 6; printf("%d\n", x);
    x |= 9; printf("%d\n", x);
    x ^= 5; printf("%d\n", x);
    unsigned char small = 250;
    small += 10;
    printf("%d\n", small);
    return 0;
}

// OUTPUT: 5 7 7 5 5
// OUTPUT: -128
// OUTPUT: 0
// OUTPUT: 4294967295
// OUTPUT: 10 2 3 1
// OUTPUT: 10 2
// OUTPUT: 2.500000
// OUTPUT: 13
// OUTPUT: 8
// OUTPUT: 32
// OUTPUT: 10
// OUTPUT: 2
// OUTPUT: 16
// OUTPUT: 8
// OUTPUT: 0
// OUTPUT: 9
// OUTPUT: 12
// OUTPUT: 4
// EXIT: 0
