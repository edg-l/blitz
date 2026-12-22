// OUTPUT: 5458
// EXIT: 0

extern int printf(char* fmt, ...);

int zero = 0;
int f0(unsigned char* p, int x);
int f1(unsigned char* p, int x);
int f2(unsigned char* p, int x);

__attribute__((noinline)) int f0(unsigned char* p, int x) {
    unsigned char a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 8 + x + 30) & 255;
    }
    int c6 = (s > 6941) == (x > 4);
    if (c6) {
    s = s + 5000;
    for (long i = 0 + zero0; 0 + zero0 > i; i = i + 1) {
        s = s + (((((p[29 - i]) & 63) * ((a[i]) & 63)) & (7)) & 4095);
    }
    s = s & 65535;
    }
    int c14 = s < 1671;
    if (c14 == 0) {
    for (int i = 27 + zero0; i >= 12; i = i - 1) {
        a[i] = (a[i + 1] + ((7) + (a[i * 1 + 2]))) & 255;
    }
    }
    return f1(p, x);
}

__attribute__((noinline)) int f1(unsigned char* p, int x) {
    unsigned char a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 8 + x + 14) & 255;
    }
    s = s + 5000;
    for (int i = 3 + zero0; i < 27; i = i + 1) {
        s = s + ((a[i * 1]) & 4095);
    }
    s = s & 65535;
    s = s + 5000;
    for (int i = 0 + zero0; i < 6 + zero0; i = i + 2) {
        a[2 * (13 - i)] = ((a[i * 2 + 3]) ^ (p[i * 1 + 3])) & 255;
    }
    s = s & 65535;
    return f2(p, x);
}

__attribute__((noinline)) int f2(unsigned char* p, int x) {
    unsigned char a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 4 + x + 11) & 255;
    }
    s = s + 5000;
    for (long i = 1; i <= 8; i = i + 2) {
        p[i] = ((i) | (i)) & 255;
    }
    s = s & 65535;
    return s + p[29] * 3 + a[29];
}

int main(int argc, char** argv) {
    unsigned char z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 5 + 0) & 255;
    }
    printf("%d\n", f0(z, 2));
    return 0;
}
