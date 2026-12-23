// A matrix product in a function that is handed its size and its arrays.
//
// `matmul_rt` has its size in the source, so the compiler sees 24. Here nothing is
// known: the row width is a multiply in every subscript, the trip counts are
// variables, and the three pointers may overlap.

// OUTPUT: 471187
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void multiply(int* a, int* b, int* c, int n) {
    for (int i = 0; i < n; i = i + 1) {
        for (int j = 0; j < n; j = j + 1) {
            int sum = 0;
            for (int k = 0; k < n; k = k + 1) {
                sum = sum + a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = sum & 65535;
        }
    }
}

int main(int argc, char** argv) {
    int a[1024];
    int b[1024];
    int c[1024];
    int chk = 0;
    int reps = 40 * argc;
    for (int i = 0; i < 1024; i = i + 1) {
        a[i] = (i + argc) & 31;
        b[i] = (i * 3 + argc) & 31;
        c[i] = 0;
    }
    for (int r = 0; r < reps; r = r + 1) {
        int n = 17 + (r & 15);
        multiply(a, b, c, n);
        chk = (chk + c[r & 255] + c[n * n - 1]) & 1048575;
        a[r & 255] = chk & 31;
    }
    printf("%d\n", chk);
    return 0;
}
