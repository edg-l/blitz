// Nested loops with early exits, else-if chains and loop-carried state.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int find(int* a, int n, int key) {
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            if (a[i] + a[j] == key) { return i * 100 + j; }
        }
    }
    return -1;
}
int collatz(long n) { int steps = 0; while (n != 1) { if (n % 2) { n = 3 * n + 1; } else { n /= 2; } steps++; } return steps; }
int main(int argc, char** argv) {
    int a[8];
    for (int i = 0, j = 7; i < 8; i++, j--) { a[i] = i * j; }
    printf("%d %d %d\n", a[0], a[3], a[7]);
    printf("%d\n", find(a, 8, 22));
    printf("%d\n", find(a, 8, 1000));
    printf("%d\n", collatz(27));
    int n = 0;
    int i = 0;
    while (i < 100 && (n < 50 || i % 2)) { n += i; i++; }
    printf("%d %d\n", n, i);
    int x = argc;
    if (x == 1) { x = 10; } else if (x == 2) { x = 20; } else { x = 30; }
    printf("%d\n", x);
    int cnt = 0;
    for (int p = 2; p < 100; p++) {
        int prime = 1;
        for (int d = 2; d * d <= p; d++) { if (p % d == 0) { prime = 0; break; } }
        if (!prime) { continue; }
        cnt++;
    }
    printf("%d\n", cnt);
    int y = 0;
    do { y += 3; if (y > 10) { break; } } while (1);
    printf("%d\n", y);
    return 0;
}

// OUTPUT: 0 12 0
// OUTPUT: 203
// OUTPUT: -1
// OUTPUT: 111
// OUTPUT: 66 12
// OUTPUT: 10
// OUTPUT: 25
// OUTPUT: 12
// EXIT: 0
