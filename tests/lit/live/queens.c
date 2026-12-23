// Queens on a board, counted by backtracking with bit masks.
//
// Plain recursion, not in tail position: four arguments, a loop around the call, and
// values that must outlive it. What it measures is saving, restoring and the frame.

// OUTPUT: 93444
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int place(int all, int columns, int left, int right) {
    if (columns == all) {
        return 1;
    }
    int found = 0;
    int open = all & ~(columns | left | right);
    while (open != 0) {
        int bit = open & (0 - open);
        open = open ^ bit;
        found = found + place(all, columns | bit, ((left | bit) << 1) & 65535, (right | bit) >> 1);
    }
    return found;
}

int main(int argc, char** argv) {
    int chk = 0;
    int reps = 10 * argc;
    for (int r = 0; r < reps; r = r + 1) {
        int size = 6 + ((argc + r) & 3);
        chk = (chk * 3 + place((1 << size) - 1, 0, 0, 0)) & 1048575;
    }
    printf("%d\n", chk);
    return 0;
}
