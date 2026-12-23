// EXIT: 0
// OUTPUT: 135
//
// Calls inlined through a call that is itself inlined, for tests/run_lines.sh: the lines
// of `inner` belong to two calls of `middle`.
extern int printf(char* fmt, ...);
int g[8];
int inner(int x) {
    g[x & 7] = x * 3;
    return g[(x + 1) & 7];
}
int middle(int y) {
    int t = inner(y + 1);
    g[2] = t;
    return t + inner(y);
}
int main() {
    int sum = 0;
    for (int i = 0; i < 9; i = i + 1) {
        sum = sum + middle(i);
    }
    printf("%d\n", sum);
    return 0;
}
