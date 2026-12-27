// OUTPUT: 11 105 12 107
// EXIT: 0

extern int printf(char *fmt, ...);

int next(int by) {
    static int count = 10;
    int seen = 0;
    if (by > 1) {
        static int count = 100;
        count += by;
        seen = count;
    }
    if (by == 1) {
        count += by;
        seen = count;
    }
    return seen;
}

int main(void) {
    int a = next(1);
    int b = next(5);
    int c = next(1);
    int d = next(2);
    printf("%d %d %d %d\n", a, b, c, d);
    return 0;
}
