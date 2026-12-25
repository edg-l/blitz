// zlib: packs and unpacks at each level and strategy, in pieces, with a dictionary and as raw
// deflate, and with a broken input.
// WITH: zlib/adler32.c
// WITH: zlib/compress.c
// WITH: zlib/crc32.c
// WITH: zlib/deflate.c
// WITH: zlib/infback.c
// WITH: zlib/inffast.c
// WITH: zlib/inflate.c
// WITH: zlib/inftrees.c
// WITH: zlib/trees.c
// WITH: zlib/uncompr.c
// WITH: zlib/zutil.c
#include "outside.h"
#include "zlib/zlib.h"

enum { SIZE = 60000, ROOM = SIZE + SIZE / 100 + 1000 };
static uint8_t input[SIZE], packed[ROOM], unpacked[SIZE];

static const char *verdict(void) { return memcmp(input, unpacked, SIZE) ? "wrong" : "right"; }

// `in` bytes at a time go in, and `out` come out.
static uLong pack(int level, int bits, int strategy, uInt in, uInt out) {
    z_stream s;
    memset(&s, 0, sizeof s);
    int status = deflateInit2(&s, level, Z_DEFLATED, bits, 8, strategy);
    s.next_out = packed;
    for (uLong given = 0; status == Z_OK;) {
        if (s.avail_in == 0 && given < SIZE) {
            s.next_in = input + given;
            s.avail_in = SIZE - given < in ? SIZE - given : in;
            given += s.avail_in;
        }
        s.avail_out = ROOM - s.total_out < out ? ROOM - s.total_out : out;
        status = deflate(&s, given < SIZE ? Z_NO_FLUSH : Z_FINISH);
    }
    printf("packed %d %lu %lx, ", status, s.total_out, s.adler);
    deflateEnd(&s);
    return s.total_out;
}

static void unpack(uLong size, int bits, uInt in, uInt out) {
    z_stream s;
    memset(&s, 0, sizeof s);
    memset(unpacked, 0, SIZE);
    int status = inflateInit2(&s, bits);
    s.next_in = packed;
    s.next_out = unpacked;
    while (status == Z_OK && s.total_in < size) {
        s.avail_in = size - s.total_in < in ? size - s.total_in : in;
        s.avail_out = SIZE - s.total_out < out ? SIZE - s.total_out : out;
        status = inflate(&s, Z_NO_FLUSH);
    }
    printf("unpacked %d %lu %s\n", status, s.total_out, status == Z_STREAM_END ? verdict() : s.msg ? s.msg : "");
    inflateEnd(&s);
}

static void dictionary(void) {
    z_stream s;
    memset(&s, 0, sizeof s);
    deflateInit(&s, 6);
    deflateSetDictionary(&s, input, 5000);
    s.next_in = input;
    s.avail_in = SIZE;
    s.next_out = packed;
    s.avail_out = ROOM;
    int status = deflate(&s, Z_FINISH);
    uLong size = s.total_out;
    deflateEnd(&s);
    printf("dictionary: %d %lu", status, size);
    memset(&s, 0, sizeof s);
    memset(unpacked, 0, SIZE);
    inflateInit(&s);
    s.next_in = packed;
    s.avail_in = size;
    s.next_out = unpacked;
    s.avail_out = SIZE;
    printf(" %d", inflate(&s, Z_FINISH));
    printf(" %d", inflateSetDictionary(&s, input, 5000));
    status = inflate(&s, Z_FINISH);
    printf(" %d %s\n", status, verdict());
    inflateEnd(&s);
}

int main(int argc, char **argv) {
    outside_fill(input, SIZE);
    printf("%lx %lx\n", crc32(0, input, SIZE), adler32(1, input, SIZE));
    printf("%lx\n", crc32_combine(crc32(0, input, 999), crc32(0, input + 999, SIZE - 999), SIZE - 999));
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (int level = 0; level <= 9; level++) {
            uLongf size = ROOM, back = SIZE;
            int status = compress2(packed, &size, input, SIZE, level);
            memset(unpacked, 0, SIZE);
            printf("level %d: %d %lu", level, status, size);
            status = uncompress(unpacked, &back, packed, size);
            printf(" %d %lu %s\n", status, back, verdict());
            outside_show("bytes", packed, size);
        }
        for (int strategy = Z_DEFAULT_STRATEGY; strategy <= Z_FIXED; strategy++)
            unpack(pack(6, 15, strategy, 777, 333), 15, 100, 1000);
        unpack(pack(9, -9, 0, SIZE, ROOM), -9, 1, 7);
        uLong size = pack(5, 15 + 16, 0, 10000, 50);
        unpack(size, 15 + 32, 4000, SIZE);
        dictionary();
        size = pack(6, 15, 0, SIZE, ROOM);
        for (int at = 100; at < 9000; at += 1000) packed[at] ^= 0x55;
        unpack(size, 15, 500, 500);
    }
    return 0;
}
