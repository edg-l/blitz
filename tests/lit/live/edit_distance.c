// The edit distance of two strings: a table filled row by row.
//
// Each cell is the smallest of three neighbours, one of them the cell just computed, so
// the row is a chain of comparisons that cannot be done four at a time as written.

// OUTPUT: 169
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int distance(unsigned char* a, int n, unsigned char* b, int m) {
    int row[129];
    for (int j = 0; j <= m; j = j + 1) {
        row[j] = j;
    }
    for (int i = 1; i <= n; i = i + 1) {
        int corner = row[0];
        row[0] = i;
        for (int j = 1; j <= m; j = j + 1) {
            int best = corner + (a[i - 1] != b[j - 1]);
            corner = row[j];
            if (corner + 1 < best) {
                best = corner + 1;
            }
            if (row[j - 1] + 1 < best) {
                best = row[j - 1] + 1;
            }
            row[j] = best;
        }
    }
    return row[m];
}

int main(int argc, char** argv) {
    unsigned char a[128];
    unsigned char b[128];
    int chk = 0;
    int reps = 2 * argc;
    int x = argc;
    for (int i = 0; i < 128; i = i + 1) {
        x = (x * 1103 + 12345) & 1048575;
        a[i] = 97 + ((x >> 9) & 7);
        b[i] = 97 + ((x >> 14) & 7);
    }
    for (int r = 0; r < reps; r = r + 1) {
        chk = (chk + distance(a, 96 + (r & 31), b, 128 - (r & 15))) & 1048575;
        a[r & 127] = 97 + (chk & 7);
    }
    printf("%d\n", chk);
    return 0;
}
