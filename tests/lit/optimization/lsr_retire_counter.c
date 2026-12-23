// Loop strength reduction removing a counter that only addresses and the exit test read.
//
// `row[j]` fits an addressing mode and is left alone when something else needs `j`.
// In `cells` nothing does once `b[j - 1]` is a pointer, so `row[j]` becomes one too,
// and the loop has no sign extension and no counter. In `numbered` the stored value
// is the counter, which stays. `backward` and `none` run the test the other way and
// not at all.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # cells
// CHECK: movzx
// CHECK-NOT: movsxd
// CHECK: {{j(be|b|a|ae) }}
// CHECK-LABEL: # numbered
// OUTPUT: 176911
// OUTPUT: 422501
// OUTPUT: 8526
// OUTPUT: 0
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int cells(int* row, unsigned char* b, int m) {
    int last = 0;
    for (int j = 1; j <= m; j = j + 1) {
        last = (last ^ row[j]) + b[j - 1];
        row[j] = last;
    }
    return last;
}

__attribute__((noinline)) int numbered(int* row, unsigned char* b, int m) {
    int sum = 0;
    for (int j = 1; j <= m; j = j + 1) {
        sum = (sum ^ row[j]) + b[j - 1];
        row[j] = j;
    }
    return sum;
}

__attribute__((noinline)) int backward(int* row, unsigned char* b, int m) {
    int last = 0;
    for (int j = m; j >= 1; j = j - 1) {
        last = (last ^ row[j]) + b[j - 1];
        row[j] = last;
    }
    return last;
}

int sum_of(int* row) {
    int s = 0;
    for (int i = 0; i < 65; i = i + 1) {
        s = s + row[i];
    }
    return s;
}

int main(int argc, char** argv) {
    int row[65];
    unsigned char b[64];
    for (int i = 0; i < 65; i = i + 1) {
        row[i] = 0;
    }
    for (int i = 0; i < 64; i = i + 1) {
        b[i] = i * 5 + argc;
    }
    int m = 60 + argc;
    cells(row, b, m);
    printf("%d\n", sum_of(row));
    backward(row, b, m);
    printf("%d\n", sum_of(row));
    numbered(row, b, m - argc);
    printf("%d\n", sum_of(row) - row[64]);
    printf("%d\n", cells(row, b, argc - 1) + numbered(row, b, 0 - argc));
    return 0;
}
