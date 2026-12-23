// The smallest and the largest element of an array.
//
// A reduction whose step is a choice between the total and the element. The array is
// in random order, and only the first few rounds change either total.

// OUTPUT: 1003096
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int largest(int* v, int n) {
    int best = v[0];
    for (int i = 1; i < n; i = i + 1) {
        if (v[i] > best) {
            best = v[i];
        }
    }
    return best;
}

__attribute__((noinline)) int spread(int* v, int n) {
    int low = v[0];
    int high = v[0];
    for (int i = 1; i < n; i = i + 1) {
        low = v[i] < low ? v[i] : low;
        high = v[i] > high ? v[i] : high;
    }
    return high - low;
}

int main(int argc, char** argv) {
    int v[1024];
    int chk = 0;
    int reps = 60 * argc;
    int x = argc;
    for (int i = 0; i < 1024; i = i + 1) {
        x = (x * 1103 + 12345) & 1048575;
        v[i] = x - 524288;
    }
    for (int r = 0; r < reps; r = r + 1) {
        chk = (chk + largest(v, 1000 + (r & 15))) & 1048575;
        chk = (chk + spread(v, 1024 - (r & 7))) & 1048575;
        v[(r * 13) & 1023] = chk - 524288;
    }
    printf("%d\n", chk);
    return 0;
}
