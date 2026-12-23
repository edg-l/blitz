// glibc's backtrace() walks the unwind tables, so it finds one more frame for each
// level of recursion. The call with nine arguments has three of them on the stack.

// OUTPUT: 7 7
// EXIT: 0

extern int printf(char* fmt, ...);
extern int backtrace(long* frames, int size);

__attribute__((noinline)) int depth(int levels) {
    long frames[64];
    if (levels == 0) {
        return backtrace(&frames[0], 64);
    }
    return depth(levels - 1) + 0 * (int)frames[levels];
}

__attribute__((noinline)) int nine(int a, int b, int c, int d, int e, int f, int g, int h, int i) {
    long frames[64];
    if (i == 0) {
        return backtrace(&frames[0], 64);
    }
    int below = nine(b, c, d, e, f, g, h, a, i - 1);
    return below + a - a;
}

int main() {
    int flat = depth(0);
    int stacked = nine(1, 2, 3, 4, 5, 6, 7, 8, 0);
    printf("%d %d\n", depth(7) - flat, nine(1, 2, 3, 4, 5, 6, 7, 8, 7) - stacked);
    return 0;
}
