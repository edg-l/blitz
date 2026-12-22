// OUTPUT: 17251
// EXIT: 0

extern int printf(char* fmt, ...);

int zero = 0;
int f0(long* p, int x);
int f1(long* p, int x);

__attribute__((noinline)) int h0(long* d, long* q, int n, int s) {
    for (int i = n - 1; i >= 0; i = i - 1) {
        s = s + (q[i] * 1);
    }
    return s;
}

__attribute__((noinline)) int h1(long* d, long* q, long* t, int n, int s) {
    for (unsigned int i = 0; i != n; i = i + 1) {
        d[i] = (d[i] * 6) & 4095;
        d[i] = (q[i + 1] + d[i + 1] * 5) & 4095;
    }
    return s;
}

__attribute__((noinline)) int h2(long* d, long* q, int n, int s) {
    for (unsigned long i = 0; i < 3; i = i + 1) {
        s = (s + (q[i] * 2)) & 1023;
    }
    return s;
}

__attribute__((noinline)) int f0(long* p, int x) {
    long a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 7 + x + 28) & 4095;
    }
    s = s + 5000;
    for (int i = 12; i != 0; i = i - 1) {
        a[21 - i] = (((p[24 - i * 1]) + (a[i * 1 + 0])) & (i)) & 4095;
    }
    s = s & 65535;
    s = s + (h0(p + 7, p + 11, 0, x) & 65535);
    s = s & 65535;
    s = s + 5000;
    for (int i = 0; i < 0 + zero0; i = i + 3) {
        a[1 * (30 - i)] = (((a[i * 1 + 3]) + (i)) | (p[14 - i])) & 4095;
    }
    s = s & 65535;
    return f1(p, s & 7);
}

__attribute__((noinline)) int f1(long* p, int x) {
    long a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 4 + x + 12) & 4095;
    }
    s = s + 5000;
    for (int i = 20; i >= 0; i = i - 3) {
        p[24 - i] = (((i) + (x)) + (p[i * 1 + 3])) & 4095;
        s = s + (((((i * 23) & 63) * ((a[1 * (31 - i)]) & 63)) + (p[i * 1 + 1])) & 4095);
    }
    s = s & 65535;
    s = s + (h1(p + 11, p + 3, p + 11, 8, x) & 65535);
    s = s & 65535;
    s = s + (h2(p + 10, p + 11, 3, x) & 65535);
    s = s & 65535;
    return s + p[10] * 3 + a[10];
}

int main(int argc, char** argv) {
    long z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 7 + 31) & 4095;
    }
    printf("%d\n", f0(z, 3));
    return 0;
}
