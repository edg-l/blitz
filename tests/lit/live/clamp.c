// Stores under a condition: samples clamped to a limit, and a running floor.
//
// `clamp` stores in both arms and `lower` in one, where the element keeps its value
// in the other rounds. Which arm runs is close to random, so a branch mispredicts.

// OUTPUT: 30118
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void clamp(int* out, int* in, int n, int limit) {
    for (int i = 0; i < n; i = i + 1) {
        if (in[i] > limit) {
            out[i] = limit;
        } else {
            out[i] = in[i];
        }
    }
}

int main(int argc, char** argv) {
    int in[1024];
    int out[1024];
    int low[1024];
    int chk = 0;
    int reps = 60 * argc;
    int x = argc;
    for (int i = 0; i < 1024; i = i + 1) {
        x = (x * 1103 + 12345) & 1048575;
        in[i] = (x >> 7) & 1023;
        low[i] = 1023;
    }
    for (int r = 0; r < reps; r = r + 1) {
        clamp(out, in, 1024, 300 + (r & 255));
        int shift = (r * 37) & 255;
        for (int i = 0; i < 1024; i = i + 1) {
            if (low[i] > out[i] + shift) {
                low[i] = out[i] + shift;
            }
        }
        chk = (chk + out[r & 1023] + low[(r * 7) & 1023]) & 1048575;
        in[r & 1023] = chk & 1023;
        low[(r * 5) & 1023] = 1023;
    }
    printf("%d\n", chk);
    return 0;
}
