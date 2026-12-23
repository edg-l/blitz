// Where the largest element is, which every "pick the best" loop asks.
//
// Two values move together under one condition, so neither is a reduction by itself.

// OUTPUT: 430626
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int best_position(int* v, int n) {
    int best = v[0];
    int at = 0;
    for (int i = 1; i < n; i = i + 1) {
        if (v[i] > best) {
            best = v[i];
            at = i;
        }
    }
    return at;
}

int main(int argc, char** argv) {
    int v[1024];
    int chk = 0;
    int reps = 100 * argc;
    int x = argc;
    for (int i = 0; i < 1024; i = i + 1) {
        x = (x * 1103 + 12345) & 1048575;
        v[i] = x;
    }
    for (int r = 0; r < reps; r = r + 1) {
        int at = best_position(v, 1000 + (r & 15));
        chk = (chk * 3 + at) & 1048575;
        v[at] = chk;
    }
    printf("%d\n", chk);
    return 0;
}
