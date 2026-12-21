// Three states where 1 and 2 reach each other and 0 reaches both: the copies
// would be a cycle entered at two places, so the loop is left as it is.

// OUTPUT: 0 73
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline))
int run(int n, int seed) {
    int state = 0;
    int hits = 0;
    int x = seed;
    for (int i = 0; i < n; i = i + 1) {
        x = (x * 13 + 7) & 1023;
        if (state == 0) {
            if (x & 1) { state = 1; } else { state = 2; }
        } else {
            if (state == 1) {
                hits = hits + 1;
                if (x & 2) { state = 2; }
            } else {
                hits = hits + 3;
                if (x & 4) { state = 1; }
            }
        }
    }
    return hits * 4 + state;
}

int main(int argc, char** argv) {
    int a = run(0, argc);
    int b = run(9, argc);
    printf("%d %d\n", a, b);
    return 0;
}
