// Helper file for multi_file_same_statics.c -- not a standalone test.
static int state = 100;
static int table[3] = {7, 8, 9};

__attribute__((noinline)) static int step(int x) { return x + table[x & 1]; }

int other_file(int x) {
    state = state + 1;
    return step(x) + state;
}
