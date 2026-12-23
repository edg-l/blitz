// Under pressure the address of `out[at1]` is computed over the register its base was
// in. The store through it may then not go back to base plus index.

// OUTPUT: 56136 556 0 7 19 0
// EXIT: 0

extern int printf(char* fmt, ...);
int main(int argc, char** argv) {
    unsigned char in[64];
    unsigned char out[64];
    for (int j = 0; j < 64; j = j + 1) {
        in[j] = (unsigned char)((j * 25 + 208) & 255);
        out[j] = (unsigned char)0;
    }
    int a = 0;
    int b = 0;
    int k = 0;
    int s = 0;
    int c = 0;
    int i = 0;
    for (int r = 0; r < 3; r = r + 1) {
        i = 0;
        while (i < 19) {
            c = (int)in[i];
                a = (a + c * 8) & 65535;
                int at1 = a & 63;
                out[at1] = (unsigned char)(c & 127);
                unsigned char was1 = (a & 127);
                int won1 = __atomic_compare_exchange_n(&out[at1], &was1, ((a + 20) & 255), 0, 5, 5);
                    s = 7;
            b = (b + (int)out[(i + 0) & 63]) & 65535;
            i = i + 1;
        }
    }
    int total = 0;
    printf("%d %d %d %d %d %d\n", a, b, k, s, i, total);
}
