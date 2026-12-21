// Pointer arithmetic, differences, comparisons and negative subscripts (C17 6.5.6).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    int arr[10];
    for (int i = 0; i < 10; i++) { arr[i] = i * i; }
    int* p = arr;
    int* q = &arr[7];
    printf("%ld\n", q - p);
    printf("%ld\n", p - q);
    printf("%d\n", *(p + 3));
    printf("%d\n", *(q - 2));
    printf("%d\n", q[-1]);
    printf("%d %d\n", q > p, q == p + 7);
    long larr[4];
    long* lp = larr;
    long* lq = lp + 3;
    printf("%ld\n", lq - lp);
    char buf[8];
    char* cp = buf;
    char* cq = &buf[5];
    printf("%ld\n", cq - cp);
    int** pp = &p;
    printf("%d\n", (*pp)[4]);
    p++;
    printf("%d\n", *p);
    p += 2;
    printf("%d\n", *p);
    p--;
    printf("%d\n", *p);
    int idx = -1;
    printf("%d\n", q[idx]);
    unsigned u = 2;
    printf("%d\n", p[u]);
    return 0;
}

// OUTPUT: 7
// OUTPUT: -7
// OUTPUT: 9
// OUTPUT: 25
// OUTPUT: 36
// OUTPUT: 1 1
// OUTPUT: 3
// OUTPUT: 5
// OUTPUT: 16
// OUTPUT: 1
// OUTPUT: 9
// OUTPUT: 4
// OUTPUT: 36
// OUTPUT: 16
// EXIT: 0
