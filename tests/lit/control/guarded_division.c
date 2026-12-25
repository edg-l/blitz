// A division guarded by a test of its divisor stays behind the test, also as part of a
// larger value that both ways out of a later branch need.
// OUTPUT: 0 110 90 2147483647

extern int printf(char* fmt, ...);

__attribute__((noinline)) int two_arms(int v, int k, int t) {
    int r = 0;
    if (v != 0) {
        if (k > 3) {
            r = (t ^ (100 / v)) + 1;
        } else {
            r = (t ^ (100 / v)) * 3;
        }
    }
    return r;
}

__attribute__((noinline)) int one_guard(int v, int k, int t) {
    int r = 0;
    if (k > 3) {
        if (v != 0) {
            r = (t ^ (100 / v)) + 1;
        }
    } else {
        if (v != 0) {
            r = (t ^ (100 / v)) * 3;
        }
    }
    return r;
}

__attribute__((noinline)) int in_a_loop(int* p, int n, int d) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        if (d != 0) {
            s = s + p[i] / 7 + 1000 / d;
        }
    }
    return s;
}

__attribute__((noinline)) int never_entered(int n, int d) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        s = s + 1000 / d;
    }
    return s;
}

__attribute__((noinline)) int least(int a, int b, int k) {
    if (k > 3) {
        if (b != -1) {
            return (k ^ (a / b)) + 1;
        }
    } else {
        if (b != -1) {
            return (k ^ (a / b)) * 5;
        }
    }
    return 2147483647;
}

int main() {
    int p[4];
    for (int i = 0; i < 4; i = i + 1) {
        p[i] = i;
    }
    printf("%d %d %d %d\n", one_guard(0, 9, 5) + one_guard(0, 1, 5) + two_arms(0, 9, 5) + in_a_loop(p, 4, 0)
        + never_entered(0, 0), one_guard(1, 9, 9) , two_arms(3, 1, 63), least(-2147483647 - 1, -1, 2));
    return 0;
}
