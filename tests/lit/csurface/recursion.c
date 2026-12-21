// Direct, nested and mutual recursion.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
long fib(int n) { if (n < 2) { return n; } return fib(n - 1) + fib(n - 2); }
int ack(int m, int n) {
    if (m == 0) { return n + 1; }
    if (n == 0) { return ack(m - 1, 1); }
    return ack(m - 1, ack(m, n - 1));
}
int even(int n);
int odd(int n) { if (n == 0) { return 0; } return even(n - 1); }
int even(int n) { if (n == 0) { return 1; } return odd(n - 1); }
double power(double b, int e) { if (e == 0) { return 1.0; } return b * power(b, e - 1); }
int main() {
    printf("%ld\n", fib(30));
    printf("%d\n", ack(2, 3));
    printf("%d %d\n", even(10), odd(7));
    printf("%f\n", power(1.5, 10));
    return 0;
}

// OUTPUT: 832040
// OUTPUT: 9
// OUTPUT: 1 1
// OUTPUT: 57.665039
// EXIT: 0
