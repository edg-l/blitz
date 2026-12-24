// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// Labels: forwards, backwards, out of nested loops, and past a declaration.
// OUTPUT: 607 -1 111
// OUTPUT: 9 4 4 11
// EXIT: 0

extern int printf(char *fmt, ...);

__attribute__((noinline)) int find(int limit, int sum) {
    int i;
    int j;
    for (i = 0; i < limit; i++)
        for (j = 0; j < limit; j++)
            if (i * j == sum) goto found;
    return -1;
found:
    return i * 100 + j;
}

__attribute__((noinline)) int collatz(int n) {
    int steps = 0;
again:
    if (n == 1) goto done;
    n = n & 1 ? 3 * n + 1 : n / 2;
    steps++;
    goto again;
done:
    return steps;
}

__attribute__((noinline)) int past(int skip) {
    int r = 1;
    if (skip) goto end;
    int late = 5;
    r += late;
end:
    late = 3;
    return r + late;
}

// `continue` in a `do` goes to the condition.
__attribute__((noinline)) int once(int x) {
    int rounds = 0;
    do {
        rounds++;
        if (x > 3) continue;
        rounds += 10;
    } while (x-- > 5);
    return rounds;
}

int main(void) {
    printf("%d %d %d\n", find(10, 42), find(10, 97), collatz(27));
    printf("%d %d %d %d\n", past(0), past(1), once(8), once(2));
    return 0;
}
