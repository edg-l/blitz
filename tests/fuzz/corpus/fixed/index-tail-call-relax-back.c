// OUTPUT: 5268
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
        a[31 - i] = (i * 4 + x + 30) & 255;
    }
    s = s + 5000;
    for (long i = 0; i < 12; i = i + 3) {
        s = (s ^ (((((p[24 - i]) & 63) * ((p[i + 2]) & 63)) + (a[i * 2])) & 4095)) & 63;
    }
    s = s & 65535;
    int c11 = s < 7158 && x > 2;
    if (c11 == 0) {
    for (int j = 0; j < 16; j = j + 1) {
        int t = j;
        for (int k = 0; k < 2 + zero0; k = k + 1) {
            t = t + (p[k] + p[k * 16 + j]);
        }
        a[j] = t & 255;
    }
    }
    return f1(p, x);
}

__attribute__((noinline)) int f1(unsigned char* p, int x) {
    unsigned char a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 3 + x + 22) & 255;
    }
    s = s + 5000;
    for (int i = 0; i <= 15 + zero0; i = i + 1) {
        s = s + a[31 - i];
    }
    s = s & 65535;
    s = s + 5000;
    for (long i = 0 + zero0; i <= 7 + zero0; i = i + 2) {
        s = (s + ((((a[13 - i * 1]) + (i)) | (p[16 - i * 1])) & 4095)) & 4095;
    }
    s = s & 65535;
    for (int i = 3; i < 18; i = i + 1) {
        p[i] = (p[i - 1] ^ (a[i + 2])) & 255;
        p[i * 1] = i;
    }
    return f2(p, (s & 7) + (x + 1) / (x + 1));
}

__attribute__((noinline)) int f2(unsigned char* p, int x) {
    unsigned char a[32];
    int s = x;
    int zero0 = zero;
    for (int i = 0; i < 32; i = i + 1) {
        a[31 - i] = (i * 2 + x + 35) & 255;
    }
    int c6 = s < 5386;
    if (c6 == 0) {
    s = s + 5000;
    for (short i = 5; i >= 3; i = i - 1) {
        s = s + p[9 - i];
    }
    s = s & 65535;
    }
    s = s + 5000;
    for (int i = 3 + zero0; 19 > i; i = i + 1) {
        p[19 - i] = (a[31 - i]) & 255;
    }
    s = s & 65535;
    return s + p[11] * 3 + a[11];
}

int main(int argc, char** argv) {
    unsigned char z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 6 + 36) & 255;
    }
    printf("%d\n", f0(z, 7));
    return 0;
}
