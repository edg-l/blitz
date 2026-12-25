// OUTPUT: 1911608543
// OUTPUT: -918
// OUTPUT: 1
// OUTPUT: 3783805987
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void f(short* a, short* w0, short* out, int n, int s) {
    short b[70];
    for (int i = 0; i < 70; i = i + 1) {
        b[i] = out[i];
    }
    int t0 = 0;
    int t1 = 0;
    int t2 = 0;
    for (int i = 0; i < 67; i = i + 1) {
        short v = a[i];
        short w = w0[i];
        short c = (-81);
        if (v == (32766)) {
            c = v;
        }
        t1 = t1 ^ (int)(v * 1);
        t0 = t0 + (int)((v >> 8));
        if (v <= (-42)) {
            t1 = t1 ^ (int)(((w >> 14) & 1023));
        } else {
            t2 = (int)((int)1) >= t2 ? (int)((int)1) : t2;
            t1 = t1 ^ (int)(v * 5);
        }
        if (v != 0) {
            t0 = t0 ^ (int)(100 / v);
        }
        int q0 = (int)v & 63;
        if (q0 > 12) {
            t0 = t0 ^ (int)(1000 / ((i & 7) + 7));
            q0 = (int)((long)v * 1103515245);
        }
        t0 = t0 ^ (int)(((long)q0 * 5 >> 3));
    }
    printf("%d\n", t0);
    printf("%d\n", t1);
    printf("%d\n", t2);
    for (int i = 0; i < 70; i = i + 1) {
        out[i] = b[i];
    }
}

int main(int argc, char** argv) {
    short a[70];
    short w[70];
    short b[70];
    for (int i = 0; i < 70; i = i + 1) {
        a[i] = (i * 29 + 27) % 120 - 50;
        if (i % 8 == 5) {
            a[i] = (short)(32768 - (i / 8 & 1));
        }
        if (i % 8 == 0) {
            a[i] = (short)(0 - (i / 8 & 1));
        }
        w[i] = (i * 49 + 27) % 120 - 50;
        if (i % 8 == 1) {
            w[i] = (short)(32768 - (i / 8 & 1));
        }
        if (i % 8 == 4) {
            w[i] = (short)(0 - (i / 8 & 1));
        }
        b[i] = i;
    }
    f(a, w, b, 67, 15);
    unsigned int check = 0;
    for (int i = 0; i < 70; i = i + 1) {
        check = check * 31 + (unsigned int)b[i];
    }
    printf("%u\n", check);
    return 0;
}
