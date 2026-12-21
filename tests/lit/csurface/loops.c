// for, while and do-while with break, continue and unsigned counters.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    int t = 0;
    for (int i = 0; i < 10; i++) {
        if (i == 2) { continue; }
        if (i == 8) { break; }
        t += i;
    }
    printf("%d\n", t);
    int n = 0;
    do { n++; } while (n < 5);
    printf("%d\n", n);
    int k = 10;
    do { k++; } while (k < 5);
    printf("%d\n", k);
    int c = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if (j > i) { break; }
            if ((i + j) % 2) { continue; }
            c++;
        }
    }
    printf("%d\n", c);
    int w = 0;
    while (1) { w++; if (w > 6) { break; } }
    printf("%d\n", w);
    int d = 0;
    do { d++; if (d == 2) { continue; } } while (d < 4);
    printf("%d\n", d);
    unsigned u = 3;
    int cnt = 0;
    while (u--) { cnt++; }
    printf("%d %u\n", cnt, u);
    int s = 0;
    for (int i = 10; i > 0; i -= 3) { s += i; }
    printf("%d\n", s);
    for (;;) { s++; if (s > 30) { break; } }
    printf("%d\n", s);
    return 0;
}

// OUTPUT: 26
// OUTPUT: 5
// OUTPUT: 11
// OUTPUT: 6
// OUTPUT: 7
// OUTPUT: 4
// OUTPUT: 3 4294967295
// OUTPUT: 22
// OUTPUT: 31
// EXIT: 0
