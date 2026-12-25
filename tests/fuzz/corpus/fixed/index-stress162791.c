// STRESS: 162791
// OUTPUT: 25632
// EXIT: 0

extern int printf(char* fmt, ...);

int zero = 0;
int f0(short* p, int x);
int f1(short* p, int x);
int f2(short* p, int x);

__attribute__((noinline)) int h0(short* d, short* q, short* t, int n, int s) {
    for (int i = n - 1; i >= 0; i = i - 1) {
        t[i] = (d[i] * 6) & 4095;
    }
    return s;
}

__attribute__((noinline)) int h1(short* d, short* q, short* t, int n, int s) {
    for (int i = 0; i < 0; i = i + 1) {
        d[i + 8] = (d[i] + d[i + 8] * 6) & 4095;
    }
    return s;
}

__attribute__((noinline)) int f0(short* p, int x) {
    short a[32];
    short b[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 5 + x + 36) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[i] = (i * 2 + x + 31) & 4095;
    }
    s = s + 5000;
    for (short i = 0 + zero0; (0 - 2147483647) - 1 + 2 + zero0 > i; i = i + 2) {
        a[i + 29] = ((((p[4 * (14 - i)]) & 63) * ((p[2]) & 63)) & (p[i])) & 4095;
    }
    s = s & 65535;
    s = s + (h0(a + 8, p + 9, b + 6, 0, x) & 65535);
    s = s & 65535;
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + p[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + a[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + b[i]) & 65535;
    }
    return f1(b, (s & 7) + (x + 1) / (x + 1));
}

int f1(short* p, int x) {
    short a[32];
    short b[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 6 + x + 4) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[31 - i] = (i * 3 + x + 8) & 4095;
    }
    if (zero0 == 0) {
        int last = 1;
        int g = 1;
        while (10 + zero0 > g) {
            for (int i = 0; i + (g << 1) < 31; i = i + 1) {
                s = (s + p[i + (g << 1)] * 3) & 65535;
            }
            g = g + 1;
        }
        s = (s + (g & 63) * 5 + last) & 65535;
    }
    s = s + 5000;
    for (int i = 8; i != 0; i = i - 1) {
        s = s + p[1 * (23 - i)];
    }
    s = s & 65535;
    int w26 = 7 + zero0;
    for (int k = 0; k < 0 + zero0; k = k + 1) {
        s = (s + a[k * w26 + k + 1] * 3) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + p[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + a[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + b[i]) & 65535;
    }
    return f2(b, (s & 7) + (x + 1) / (x + 1));
}

__attribute__((noinline)) int f2(short* p, int x) {
    short a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 5 + x + 20) & 4095;
    }
    s = s + (h1(p + 1, p + 5, p + 3, 0, x) & 65535);
    s = s & 65535;
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + p[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + a[i]) & 65535;
    }
    return s + p[22] * 3 + a[22];
}

int main(int argc, char** argv) {
    short z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 1 + 4) & 4095;
    }
    printf("%d\n", f0(z, 8));
    return 0;
}
