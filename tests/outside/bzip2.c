// bzip2: packs and unpacks with blocks of several sizes, and reads a broken input.
// FLAGS: -DBZ_NO_STDIO
// WITH: bzip2/blocksort.c
// WITH: bzip2/bzlib.c
// WITH: bzip2/compress.c
// WITH: bzip2/crctable.c
// WITH: bzip2/decompress.c
// WITH: bzip2/huffman.c
// WITH: bzip2/randtable.c
#include "outside.h"
#include "bzip2/bzlib.h"

enum { SIZE = 300000, ROOM = SIZE + SIZE / 50 + 1000 };
static uint8_t input[SIZE], unpacked[SIZE];
static uint8_t packed[ROOM];

void bz_internal_error(int code) {
    printf("internal error %d\n", code);
    exit(4);
}

int main(int argc, char **argv) {
    outside_fill(input, SIZE);
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (int blocks = 1; blocks <= 9; blocks += 4) {
            unsigned size = ROOM, back = SIZE;
            int status = BZ2_bzBuffToBuffCompress((char *)packed, &size, (char *)input, SIZE, blocks, 0, 30);
            printf("%d: %d ", blocks, status);
            outside_show("packed", packed, size);
            status = BZ2_bzBuffToBuffDecompress((char *)unpacked, &back, (char *)packed, size, 0, 0);
            printf("%d %u %d\n", status, back, memcmp(input, unpacked, SIZE));
            back = SIZE;
            printf("small %d\n", BZ2_bzBuffToBuffDecompress((char *)unpacked, &back, (char *)packed, size, 1, 0));
            packed[size / 2] ^= 4;
            back = SIZE;
            printf("broken %d\n", BZ2_bzBuffToBuffDecompress((char *)unpacked, &back, (char *)packed, size, 0, 0));
        }
        // Long runs, which the sorting has a way of its own for.
        memset(input + SIZE / 2, 'x', SIZE / 4);
    }
    return 0;
}
