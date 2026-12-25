// zstd: packs and unpacks at every kind of level, with a dictionary and in pieces, and reads a
// broken input.
// FLAGS: -U__SSE2__ -DZSTD_DISABLE_ASM -DDYNAMIC_BMI2=0 -DMEM_FORCE_MEMORY_ACCESS=0 -DXXH_FORCE_MEMORY_ACCESS=0
// WITH: zstd/lib/common/debug.c
// WITH: zstd/lib/common/entropy_common.c
// WITH: zstd/lib/common/error_private.c
// WITH: zstd/lib/common/fse_decompress.c
// WITH: zstd/lib/common/xxhash.c
// WITH: zstd/lib/common/zstd_common.c
// WITH: zstd/lib/compress/fse_compress.c
// WITH: zstd/lib/compress/hist.c
// WITH: zstd/lib/compress/huf_compress.c
// WITH: zstd/lib/compress/zstd_compress.c
// WITH: zstd/lib/compress/zstd_compress_literals.c
// WITH: zstd/lib/compress/zstd_compress_sequences.c
// WITH: zstd/lib/compress/zstd_compress_superblock.c
// WITH: zstd/lib/compress/zstd_double_fast.c
// WITH: zstd/lib/compress/zstd_fast.c
// WITH: zstd/lib/compress/zstd_lazy.c
// WITH: zstd/lib/compress/zstd_ldm.c
// WITH: zstd/lib/compress/zstd_opt.c
// WITH: zstd/lib/compress/zstd_preSplit.c
// WITH: zstd/lib/decompress/huf_decompress.c
// WITH: zstd/lib/decompress/zstd_ddict.c
// WITH: zstd/lib/decompress/zstd_decompress_block.c
// WITH: zstd/lib/decompress/zstd_decompress.c
#include "outside.h"
#include "zstd/lib/zstd.h"

enum { SIZE = 400000, ROOM = SIZE + SIZE / 100 + 1000 };
static uint8_t input[SIZE], packed[ROOM], unpacked[SIZE];

static size_t in_pieces(ZSTD_CCtx *context) {
    ZSTD_CCtx_reset(context, ZSTD_reset_session_and_parameters);
    ZSTD_CCtx_setParameter(context, ZSTD_c_compressionLevel, 5);
    ZSTD_CCtx_setParameter(context, ZSTD_c_checksumFlag, 1);
    ZSTD_CCtx_setParameter(context, ZSTD_c_enableLongDistanceMatching, 1);
    ZSTD_outBuffer out = {packed, ROOM, 0};
    for (size_t at = 0; at < SIZE; at += 10007) {
        size_t size = SIZE - at < 10007 ? SIZE - at : 10007;
        ZSTD_inBuffer in = {input + at, size, 0};
        ZSTD_EndDirective how = at + size == SIZE ? ZSTD_e_end : ZSTD_e_continue;
        while (ZSTD_compressStream2(context, &out, &in, how) != 0 && (how == ZSTD_e_end || in.pos < in.size)) {}
    }
    return out.pos;
}

int main(int argc, char **argv) {
    static const int levels[] = {-5, 1, 3, 4, 6, 9, 13, 17, 19, 22};
    outside_fill(input, SIZE);
    ZSTD_CCtx *context = ZSTD_createCCtx();
    ZSTD_DCtx *reader = ZSTD_createDCtx();
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (size_t i = 0; i < sizeof levels / sizeof *levels; i++) {
            size_t size = ZSTD_compressCCtx(context, packed, ROOM, input, SIZE, levels[i]);
            printf("%d: ", levels[i]);
            outside_show("packed", packed, size);
            size_t back = ZSTD_decompressDCtx(reader, unpacked, SIZE, packed, size);
            printf("%lu %d\n", back, memcmp(input, unpacked, SIZE));
            packed[size / 2] ^= 8;
            back = ZSTD_decompressDCtx(reader, unpacked, SIZE, packed, size);
            printf("broken %s\n", ZSTD_isError(back) ? ZSTD_getErrorName(back) : "read");
        }
        size_t size = in_pieces(context);
        outside_show("in pieces", packed, size);
        size = ZSTD_decompressDCtx(reader, unpacked, SIZE, packed, size);
        printf("%lu %d\n", size, memcmp(input, unpacked, SIZE));
        ZSTD_CCtx_reset(context, ZSTD_reset_session_and_parameters);
        size = ZSTD_compress_usingDict(context, packed, ROOM, input + 50000, 90000, input, 50000, 7);
        outside_show("dictionary", packed, size);
        size = ZSTD_decompress_usingDict(reader, unpacked, SIZE, packed, size, input, 50000);
        printf("%lu %d\n", size, memcmp(input + 50000, unpacked, 90000));
    }
    ZSTD_freeCCtx(context);
    ZSTD_freeDCtx(reader);
    return 0;
}
