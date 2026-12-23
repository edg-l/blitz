// A random number generator whose state is a global, feeding a table of counts.
//
// Each call reads what the last one stored, so the time is the chain through
// memory: a multiply, an add, and the way from the store to the next load.

// OUTPUT: 706855
// OUTPUT: 30000
// EXIT: 0

extern int printf(char* fmt, ...);

unsigned long state;
long calls;
int counts[256];

__attribute__((noinline)) int next(void) {
    state = state * 6364136223846793005 + 1442695040888963407;
    calls = calls + 1;
    return (int)(state >> 40) & 255;
}

int main(int argc, char** argv) {
    state = argc;
    int reps = 30000 * argc;
    int chk = 0;
    for (int r = 0; r < reps; r = r + 1) {
        int v = next();
        counts[v] = counts[v] + 1;
        chk = (chk + counts[(chk + v) & 255]) & 1048575;
    }
    printf("%d\n", chk);
    printf("%ld\n", calls);
    return 0;
}
