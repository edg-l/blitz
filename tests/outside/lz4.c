// lz4: packs and unpacks at each speed and level, as a stream, and with a broken input.
#include "outside.h"
#define LZ4LIB_VISIBILITY
#include "lz4/lib/lz4.c"
#include "lz4/lib/lz4hc.c"

enum { SIZE = 60000, ROOM = SIZE + SIZE / 255 + 16, BLOCK = 7000 };
static char input[SIZE], packed[ROOM], unpacked[SIZE];

static void check(const char *what, int size) {
    memset(unpacked, 0, SIZE);
    int got = LZ4_decompress_safe(packed, unpacked, size, SIZE);
    printf("%s: %d bytes, %d back, %s\n", what, size, got, memcmp(input, unpacked, SIZE) ? "wrong" : "right");
    outside_show(what, (uint8_t *)packed, size);
}

static void stream(void) {
    static LZ4_stream_t writer;
    LZ4_streamDecode_t reader;
    LZ4_resetStream_fast(&writer);
    LZ4_setStreamDecode(&reader, 0, 0);
    int total = 0;
    for (int at = 0; at < SIZE; at += BLOCK) {
        int part = SIZE - at < BLOCK ? SIZE - at : BLOCK;
        int size = LZ4_compress_fast_continue(&writer, input + at, packed, part, ROOM, 1);
        total += size + LZ4_decompress_safe_continue(&reader, packed, unpacked + at, size, part);
    }
    printf("stream: %d %s\n", total, memcmp(input, unpacked, SIZE) ? "wrong" : "right");
}

int main(int argc, char **argv) {
    outside_fill((uint8_t *)input, SIZE);
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        check("fast", LZ4_compress_default(input, packed, SIZE, ROOM));
        check("faster", LZ4_compress_fast(input, packed, SIZE, ROOM, 17));
        for (int level = 3; level <= 12; level += 3) {
            printf("level %d ", level);
            check("high", LZ4_compress_HC(input, packed, SIZE, ROOM, level));
        }
        int room = SIZE;
        int size = LZ4_compress_destSize(input, packed, &room, 9000);
        printf("to a size: %d from %d\n", size, room);
        printf("a part: %d\n", LZ4_decompress_safe_partial(packed, unpacked, size, 5000, SIZE));
        stream();
        for (int at = 100; at < 9000; at += 1000) packed[at] ^= 0x55;
        printf("broken: %d\n", LZ4_decompress_safe(packed, unpacked, size, SIZE) < 0);
    }
    return 0;
}
