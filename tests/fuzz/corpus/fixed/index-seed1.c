// A loop reading `a[n - i]` went into lanes as if the subscript followed the
// counter, so -O1 summed the wrong elements.
// OUTPUT: 2529
// EXIT: 0

extern int printf(char* fmt, ...);

int f0(int* p, int x);
int f1(int* p, int x);
int f2(int* p, int x);

__attribute__((noinline)) int f0(int* p, int x) {
    int a[32];
    int b[32];
    int s = x;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 8 + x + 30) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[i] = (i * 4 + x + 6) & 4095;
    }
    for (int i = 0; i < 16; i = i + 1) {
        p[i * 1 + 2] = (p[i]) & 4095;
    }
    s = s & 65535;
    for (int i = 0; i < 12; i = i + 1) {
        b[i * 1] = (x) & 4095;
    }
    s = s & 65535;
    return f1(p, x);
}

int f1(int* p, int x) {
    int a[32];
    int b[32];
    int s = x;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 4 + x + 19) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[i] = (i * 8 + x + 32) & 4095;
    }
    for (int i = 0; i < 15; i = i + 1) {
        p[1 * (14 - i)] = (((b[i * 1 + 1]) + (p[i * 2 + 1])) + (b[25 - i])) & 4095;
    }
    s = s & 65535;
    return f2(b, (s & 7) + (x + 1) / (x + 1));
}

__attribute__((noinline)) int f2(int* p, int x) {
    int a[32];
    int b[32];
    int s = x;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 8 + x + 17) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[31 - i] = (i * 1 + x + 24) & 4095;
    }
    for (int i = 31; i >= 0; i = i - 2) {
        p[i] = ((((p[i]) & 63) * ((p[i * 1]) & 63)) & (p[i * 1])) & 4095;
    }
    s = s & 65535;
    for (int i = 0; i < 15; i = i + 1) {
        p[19 - i] = (b[i * 2 + 2]) & 4095;
    }
    s = s & 65535;
    for (int i = 0; i < 9; i = i + 1) {
        s = s + ((a[i * 1]) & 4095);
    }
    s = s & 65535;
    return s + p[2] * 3 + a[2];
}

int main(int argc, char** argv) {
    int z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 2 + 16) & 4095;
    }
    printf("%d\n", f0(z, 2));
    return 0;
}
