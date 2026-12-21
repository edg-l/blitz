// Two defects in one program: a subscript running against the counter was
// vectorized, and a local array was passed in tail position after its frame had
// been freed.
// OUTPUT: 301
// EXIT: 0

extern int printf(char* fmt, ...);

int f0(int* p, int x);
int f1(int* p, int x);
int f2(int* p, int x);

__attribute__((noinline)) int f0(int* p, int x) {
    int a[32];
    int s = x;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 1 + x + 30) & 4095;
    }
    for (int i = 26; i >= 3; i = i - 1) {
        s = s + ((((p[i * 1 + 1]) + (a[i * 1 + 0])) ^ (a[1 * (26 - i)])) & 4095);
        a[i] = (((p[i * 1]) | (p[i * 1 + 0])) - (a[i])) & 4095;
    }
    s = s & 65535;
    return f1(a, x);
}

__attribute__((noinline)) int f1(int* p, int x) {
    int a[32];
    int b[32];
    int s = x;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 4 + x + 2) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[31 - i] = (i * 2 + x + 6) & 4095;
    }
    for (int i = 3; i < 12; i = i + 1) {
        b[1 * (19 - i)] = (((a[23 - i]) & 63) * ((b[i * 2]) & 63)) & 4095;
    }
    s = s & 65535;
    return f2(a, x);
}

__attribute__((noinline)) int f2(int* p, int x) {
    int a[32];
    int b[32];
    int s = x;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 1 + x + 26) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[i] = (i * 6 + x + 1) & 4095;
    }
    for (int i = 0; i < 9; i = i + 3) {
        b[i * 1] = (b[i * 1 + 1]) & 4095;
    }
    s = s & 65535;
    for (int i = 3; i < 30; i = i + 3) {
        b[28 - i] = ((p[i * 1]) | (i)) & 4095;
    }
    s = s & 65535;
    for (int i = 8; i >= 1; i = i - 1) {
        p[i * 1 + 0] = (((p[12 - i * 1]) - (a[4 * (8 - i)])) + (a[1 * (26 - i)])) & 4095;
        b[i + 14] = (((7) | (b[i * 1 + 2])) ^ (7)) & 4095;
    }
    s = s & 65535;
    return s + p[18] * 3 + a[18];
}

int main(int argc, char** argv) {
    int z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 3 + 23) & 4095;
    }
    printf("%d\n", f0(z, 8));
    return 0;
}
