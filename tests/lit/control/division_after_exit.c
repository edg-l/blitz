// A call that does not return keeps the division behind it from running.
// OUTPUT: 23
// OUTPUT: 109
// OUTPUT: stopped
// EXIT: 3

extern int printf(char* fmt, ...);
extern void exit(int code);

__attribute__((noinline)) void check(int d) {
    if (d == 0) {
        printf("stopped\n");
        exit(3);
    }
}

__attribute__((noinline)) int once(int d, int x) {
    int a = x * 3;
    check(d);
    return a + 100 / d;
}

__attribute__((noinline)) int every_round(int d, int n) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        check(d);
        s = s + 100 / d + i;
    }
    return s;
}

int main(int argc, char** argv) {
    printf("%d\n", once(5, argc));
    printf("%d\n", every_round(3, 3) + argc * 7);
    return argc > 5 ? every_round(0, 4) : once(0, 1);
}
