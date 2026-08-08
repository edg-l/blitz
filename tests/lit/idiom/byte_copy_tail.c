// A copy whose trip count is not a multiple of sixteen, and one whose buffers
// overlap.
//
// The first copies [0, 100): six whole vectors cover [0, 96) and the original
// loop runs the remaining four iterations, entered at 96 with its own test
// unchanged. Getting the boundary wrong shows up in the checksum, which is why
// this is an OUTPUT test rather than an asm one.
//
// The second reads and writes the same buffer, where sixteen bytes at a time is
// a different answer from one at a time. It must stay scalar.

// OUTPUT: 4950
// OUTPUT: 5050
// OUTPUT: 5050
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    unsigned char src[128];
    unsigned char dst[128];
    int i = 0;
    for (i = 0; i < 128; i = i + 1) {
        src[i] = (unsigned char)0;
        dst[i] = (unsigned char)0;
    }
    for (i = 0; i < 101; i = i + 1) {
        src[i] = (unsigned char)((i * argc) & 255);
    }

    // 100 iterations: six vectors and a four-iteration scalar tail.
    for (i = 0; i < 100; i = i + 1) {
        dst[i] = src[i];
    }
    int copied = 0;
    for (i = 0; i < 128; i = i + 1) {
        copied = copied + (int)dst[i];
    }
    printf("%d\n", copied);

    // The whole buffer, so the tail is empty and dst[100] is picked up too.
    for (i = 0; i < 128; i = i + 1) {
        dst[i] = src[i];
    }
    int all = 0;
    for (i = 0; i < 128; i = i + 1) {
        all = all + (int)dst[i];
    }
    printf("%d\n", all);

    // Overlapping: each byte takes its right-hand neighbour, which a
    // sixteen-byte copy would not reproduce. The sum is unchanged only because
    // the byte shifted off the front is zero; the bytes themselves all move.
    for (i = 0; i < 127; i = i + 1) {
        src[i] = src[i + 1];
    }
    int shifted = 0;
    for (i = 0; i < 128; i = i + 1) {
        shifted = shifted + (int)src[i];
    }
    printf("%d\n", shifted);
    return 0;
}

// Two copies vectorize and the overlapping one does not, so there are exactly
// two loads and two stores of a vector in the function.
// CHECK-LABEL: # main
// CHECK-COUNT-4: movdqu
// CHECK-NOT: movdqu
