// Two rows of pixels mixed by a weight, a byte at a time.
//
// Bytes are widened, multiplied, added and narrowed again: work for eight lanes at once
// if the compiler sees that sixteen bits hold every step.

// OUTPUT: 37392
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void blend(unsigned char* out, unsigned char* a, unsigned char* b, int n, int weight) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (a[i] * weight + b[i] * (256 - weight)) >> 8;
    }
}

int main(int argc, char** argv) {
    unsigned char a[1024];
    unsigned char b[1024];
    unsigned char out[1024];
    int chk = 0;
    int reps = 150 * argc;
    for (int i = 0; i < 1024; i = i + 1) {
        a[i] = (i * 7 + argc) & 255;
        b[i] = (i * 13 + 5) & 255;
        out[i] = 0;
    }
    for (int r = 0; r < reps; r = r + 1) {
        blend(out, a, b, 1000 + (r & 15), (r * 5) & 255);
        chk = (chk + out[r & 1023] + out[(r * 11) & 511]) & 1048575;
        a[r & 1023] = chk & 255;
    }
    printf("%d\n", chk);
    return 0;
}
