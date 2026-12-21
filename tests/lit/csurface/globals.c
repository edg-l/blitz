// Global scalars and arrays, initialized and not, and pointers to them.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int counter = 5;
long total;
int arr[4];
void inc(void) { counter++; }
int main() {
    inc(); inc();
    printf("%d\n", counter);
    total = 1;
    for (int i = 0; i < 4; i++) { arr[i] = i + counter; total *= arr[i]; }
    printf("%ld %d\n", total, arr[3]);
    int* p = &counter;
    *p = 42;
    printf("%d\n", counter);
    return 0;
}

// OUTPUT: 7
// OUTPUT: 5040 10
// OUTPUT: 42
// EXIT: 0
