// Shadowing in nested blocks and loop scopes (C17 6.2.1).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    int x = 1;
    {
        int x = 2;
        printf("%d\n", x);
        {
            int x = 3;
            printf("%d\n", x);
        }
        printf("%d\n", x);
    }
    printf("%d\n", x);
    for (int x = 10; x < 12; x++) {
        printf("%d\n", x);
    }
    printf("%d\n", x);
    int i = 100;
    for (int i = 0; i < 2; i++) {
        int i2 = i * 2;
        printf("%d\n", i2);
    }
    printf("%d\n", i);
    if (x) {
        int x = 9;
        x = x + 1;
        printf("%d\n", x);
    }
    printf("%d\n", x);
    while (x < 3) {
        int y = x;
        x = y + 1;
    }
    printf("%d\n", x);
    return 0;
}

// OUTPUT: 2
// OUTPUT: 3
// OUTPUT: 2
// OUTPUT: 1
// OUTPUT: 10
// OUTPUT: 11
// OUTPUT: 1
// OUTPUT: 0
// OUTPUT: 2
// OUTPUT: 100
// OUTPUT: 10
// OUTPUT: 1
// OUTPUT: 3
// EXIT: 0
