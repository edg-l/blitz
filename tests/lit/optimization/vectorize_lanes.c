// Counted loops the vectorizer does sixteen bytes at a time, with trip counts
// that leave a scalar tail: 100 bytes is six vectors and four bytes over, 37
// ints nine vectors and one over, and the short loop starts at 3. The stored
// values are lane-wise in the store's width -- the counter, an invariant read
// from argc, constants, a multiply by a constant, a mask, and a load at the
// same stride -- so every lane computes what the scalar iteration would.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # main
// CHECK: paddb
// CHECK: paddw
// CHECK: paddd
// OUTPUT: 12650
// OUTPUT: 6664958
// OUTPUT: 8917
// OUTPUT: 1119176
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    unsigned char bytes[100];
    short halves[40];
    int ints[37];
    int mapped[37];
    int seed = argc * 7;
    for (int i = 0; i < 100; i = i + 1) {
        bytes[i] = (unsigned char)((i * 5 + seed) & 255);
    }
    for (int i = 3; i < 40; i = i + 1) {
        halves[i] = (short)(i * 313 - seed);
    }
    for (int i = 0; i < 37; i = i + 1) {
        ints[i] = i * 13 + seed;
    }
    for (int i = 0; i < 37; i = i + 1) {
        mapped[i] = (ints[i] << 2) + ints[i] - 3;
    }
    int sb = 0;
    for (int i = 0; i < 100; i = i + 1) {
        sb = sb + (int)bytes[i];
    }
    int sh = 0;
    for (int i = 3; i < 40; i = i + 1) {
        sh = sh + (int)halves[i] * (i + 1);
    }
    int si = 0;
    for (int i = 0; i < 37; i = i + 1) {
        si = si + ints[i];
    }
    int sm = 0;
    for (int i = 0; i < 37; i = i + 1) {
        sm = sm + mapped[i] * (i + 1);
    }
    printf("%d\n", sb);
    printf("%d\n", sh);
    printf("%d\n", si);
    printf("%d\n", sm);
    return 0;
}
