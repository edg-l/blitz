// Two files whose `static` functions and variables have the same names.
// EXTRA_FILE: helper_same_statics.c
// OUTPUT: 25 109 27 111

static int state = 20;
static int table[3] = {3, 4, 5};
extern int other_file(int x);
extern int printf(char* fmt, ...);

__attribute__((noinline)) static int step(int x) { return x * table[x & 1]; }

int main() {
    state = state + 1;
    int own = step(1) + state;
    int other = other_file(0) + 1;
    state = state + 1;
    printf("%d %d %d %d\n", own, other, step(0) + state + 5, other_file(1));
    return 0;
}
