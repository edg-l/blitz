// Two-dimensional arrays of several element types.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int trace(int* m, int n) { int t = 0; for (int i = 0; i < n; i++) { t += m[i * n + i]; } return t; }
int main() {
    int m[3][4];
    for (int i = 0; i < 3; i++) { for (int j = 0; j < 4; j++) { m[i][j] = i * 10 + j; } }
    printf("%d %d %d\n", m[0][0], m[1][2], m[2][3]);
    int sq[3][3];
    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) { sq[i][j] = i + j; } }
    printf("%d\n", trace(&sq[0][0], 3));
    char grid[2][3];
    grid[1][2] = 'z';
    grid[0][0] = 'a';
    printf("%c%c\n", grid[0][0], grid[1][2]);
    printf("%ld\n", sizeof(int[3][4]));
    long big[2][2];
    big[1][1] = 9000000000;
    printf("%ld\n", big[1][1]);
    return 0;
}

// OUTPUT: 0 12 23
// OUTPUT: 6
// OUTPUT: az
// OUTPUT: 48
// OUTPUT: 9000000000
// EXIT: 0
