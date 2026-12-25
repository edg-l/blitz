// miniz: deflate at each level, inflate in one piece and in small ones, and a zip in memory.
// FLAGS: -DMINIZ_NO_TIME -DMINIZ_NO_STDIO
// WITH: miniz/miniz.c
// WITH: miniz/miniz_tdef.c
// WITH: miniz/miniz_tinfl.c
// WITH: miniz/miniz_zip.c
#include "outside.h"
#include "miniz/miniz.h"
#include "miniz/miniz_zip.h"

enum { SIZE = 150000, ROOM = SIZE + SIZE / 10 + 1000 };
static uint8_t input[SIZE], packed[ROOM], unpacked[SIZE];

static void in_pieces(mz_ulong size) {
    mz_stream s;
    memset(&s, 0, sizeof s);
    memset(unpacked, 0, SIZE);
    int status = mz_inflateInit(&s);
    s.next_in = packed;
    s.next_out = unpacked;
    while (status == MZ_OK && s.total_in < size) {
        s.avail_in = size - s.total_in < 77 ? size - s.total_in : 77;
        s.avail_out = SIZE - s.total_out < 1001 ? SIZE - s.total_out : 1001;
        status = mz_inflate(&s, MZ_NO_FLUSH);
    }
    printf("in pieces %d %lu %d\n", status, (unsigned long)s.total_out, memcmp(input, unpacked, SIZE));
    mz_inflateEnd(&s);
}

static void zip(void) {
    mz_zip_archive archive;
    memset(&archive, 0, sizeof archive);
    printf("%d ", mz_zip_writer_init_heap(&archive, 0, 0));
    for (int i = 0; i < 5; i++) {
        char name[20];
        snprintf(name, sizeof name, "folder/%d", i);
        printf("%d ", mz_zip_writer_add_mem(&archive, name, input + i * 1000, 9000 * i, i * 2));
    }
    void *bytes;
    size_t size;
    printf("%d\n", mz_zip_writer_finalize_heap_archive(&archive, &bytes, &size));
    mz_zip_writer_end(&archive);
    memset(&archive, 0, sizeof archive);
    printf("%lu %d ", size, mz_zip_reader_init_mem(&archive, bytes, size, 0));
    printf("%u\n", mz_zip_reader_get_num_files(&archive));
    for (unsigned i = 0; i < mz_zip_reader_get_num_files(&archive); i++) {
        size_t length = 0;
        uint8_t *content = mz_zip_reader_extract_to_heap(&archive, i, &length, 0);
        outside_show("member", content, length);
        mz_free(content);
    }
    mz_zip_reader_end(&archive);
    mz_free(bytes);
}

int main(int argc, char **argv) {
    outside_fill(input, SIZE);
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (int level = 0; level <= 10; level += 2) {
            mz_ulong size = ROOM, back = SIZE;
            int status = mz_compress2(packed, &size, input, SIZE, level);
            printf("%d: %d ", level, status);
            outside_show("packed", packed, size);
            status = mz_uncompress(unpacked, &back, packed, size);
            printf("%d %lu %d\n", status, (unsigned long)back, memcmp(input, unpacked, SIZE));
            in_pieces(size);
            packed[size / 3] ^= 16;
            back = SIZE;
            printf("broken %d\n", mz_uncompress(unpacked, &back, packed, size));
        }
        zip();
    }
    return 0;
}
