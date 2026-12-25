// STRESS: 162733:forms
// CPU: x86-64-v3
// OUTPUT: 12586
// EXIT: 0

extern int printf(char* fmt, ...);

int zero = 0;
int f0(int* p, int x);
int f1(int* p, int x);
int f2(int* p, int x);

__attribute__((noinline)) void h0(int* d, int* x, int* y, int n, int m, int w) {
    for (long j = 2; j < 10; j = j + 1) {
        int t = 0;
        for (int k = 0; k < 1; k = k + 1) {
            t = t ^ (x[j] & 63) * (y[j + k] & 63);
        }
        d[j] = (t) & 4095;
    }
}

__attribute__((noinline)) void h1(int* d, int* x, int* y, int n, int m, int w) {
    for (long j = 2; j < n; j = j + 1) {
        int t = 0;
        for (int k = 3 - 1; k >= 0; k = k - 1) {
            t = t + (x[j] & 63) * (y[k * w + j] & 63);
        }
        d[j] = (t + d[j]) & 4095;
    }
}

int f0(int* p, int x) {
    int a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 6 + x + 21) & 4095;
    }
    h0(a + 9, a + 3, p + 8, 10, 1, 4);
    int c7 = s < 1;
    if (c7) {
    s = s + 5000;
    for (int i = 3; i <= 10 + zero0; i = i + 1) {
        s = (s ^ (((a[11 - i]) + (p[12 - i])) & 4095)) & 4095;
    }
    s = s & 65535;
    }
    s = s + 5000;
    for (int i = 0; i < 24; i = i + 8) {
        s = (s ^ ((((p[2]) - (a[22 - i * 1])) & (i)) & 4095)) & 255;
    }
    s = s & 65535;
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + p[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + a[i]) & 65535;
    }
    return f1(p, x);
}

__attribute__((noinline)) int f1(int* p, int x) {
    int a[32];
    int b[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 5 + x + 10) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[i] = (i * 1 + x + 26) & 4095;
    }
    s = s + 5000;
    for (long i = 0; i != 0 + zero0; i = i - 1) {
        s = s + ((((i * 23) & 63) * ((b[27 - i]) & 63)) & 4095);
        s = (s ^ (((((p[i * 1]) & 63) * ((b[30]) & 63)) & (i * 7)) & 4095)) & 63;
    }
    s = s & 65535;
    h1(p + 5, p + 4, b + 12, 6, 3, 4);
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + p[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + a[i]) & 65535;
    }
    for (int i = 0; i < 32; i = i + 1) {
        s = (s * 3 + b[i]) & 65535;
    }
    return f2(p, (s & 7) + (x + 1) / (x + 1));
}

__attribute__((noinline)) int f2(int* p, int x) {
    int a[32];
    int b[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 1 + x + 19) & 4095;
    }
    for (int i = 0; i < 32; i = i + 1) {
        b[31 - i] = (i * 8 + x + 30) & 4095;
    }
    s = s + 5000;
    for (int i = 1; i <= 24; i = i + 1) {
        b[i + 4] = ((x) + (x)) & 4095;
    }
    s = s & 65535;
    int w15 = 1 + zero0;
    for (int k = 0; k < 0 + zero0; k = k + 1) {
        s = (s + b[k * w15 + 23] * 3) & 65535;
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
    return s + p[22] * 3 + a[22];
}

int main(int argc, char** argv) {
    int z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 2 + 19) & 4095;
    }
    printf("%d\n", f0(z, 1));
    return 0;
}
