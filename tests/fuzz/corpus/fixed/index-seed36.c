// The vectorizer made a node for an induction parameter it then did not add.
// Strength reduction took the free position for its pointer, and the loop read
// through a register nothing had written.
// OUTPUT: 1114
// EXIT: 0

extern int printf(char* fmt, ...);

int f0(int* p, int x);

__attribute__((noinline)) int f0(int* p, int x) {
    int a[32];
    int s = x;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (i * 3 + x + 15) & 4095;
    }
    for (int i = 1; i < 25; i = i + 1) {
        p[i * 1 + 0] = (a[25 - i]) & 4095;
    }
    s = s & 65535;
    for (int i = 14; i >= 0; i = i - 1) {
        s = s + (((7) ^ (p[i])) & 4095);
    }
    s = s & 65535;
    for (int i = 0; i < 24; i = i + 1) {
        p[i * 1 + 2] = (a[i * 1]) & 4095;
    }
    s = s & 65535;
    return s + p[5] * 3 + a[5];
}

int main(int argc, char** argv) {
    int z[32];
    for (int i = 0; i < 32; i = i + 1) {
        z[i] = (i * 1 + 18) & 4095;
    }
    printf("%d\n", f0(z, 2));
    return 0;
}
