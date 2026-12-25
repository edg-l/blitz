// stb_image and stb_image_write: writes an image in each format and reads it back, and reads
// pictures of the PNG suite, broken ones among them.
#include "outside.h"
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_NO_SIMD
#define STBI_NO_STDIO
#define STBI_WRITE_NO_STDIO
#define STBI_NO_THREAD_LOCALS
#include "stb/stb_image.h"
#include "stb/stb_image_write.h"

enum { WIDE = 61, HIGH = 47, ROOM = 300000 };
static uint8_t pixels[WIDE * HIGH * 4], file[ROOM];
static float light[WIDE * HIGH * 3];
static int length;

static void append(void *context, void *data, int size) {
    memcpy(file + length, data, size);
    length += size;
}

static void read_back(const char *name, int channels) {
    int w = 0, h = 0, n = 0;
    uint8_t *got = stbi_load_from_memory(file, length, &w, &h, &n, channels);
    if (!got) {
        printf("%s: %s\n", name, stbi_failure_reason());
        return;
    }
    printf("%s %d: %d bytes, %d x %d x %d, ", name, channels, length, w, h, n);
    outside_show("pixels", got, (size_t)w * h * (channels ? channels : n));
    stbi_image_free(got);
}

static void written(void) {
    for (int y = 0; y < HIGH; y++)
        for (int x = 0; x < WIDE; x++)
            for (int c = 0; c < 4; c++) pixels[(y * WIDE + x) * 4 + c] = x * (c + 1) + y * 3 + outside_random() % 9;
    for (int n = 1; n <= 4; n++) {
        length = 0;
        stbi_write_png_to_func(append, 0, WIDE, HIGH, n, pixels, WIDE * n);
        outside_show("png", file, length);
        for (int want = 0; want <= 4; want++) read_back("png", want);
        length = 0;
        stbi_write_bmp_to_func(append, 0, WIDE, HIGH, n, pixels);
        read_back("bmp", 0);
        length = 0;
        stbi_write_tga_to_func(append, 0, WIDE, HIGH, n, pixels);
        read_back("tga", 0);
        for (int quality = 20; quality <= 100; quality += 40) {
            length = 0;
            stbi_write_jpg_to_func(append, 0, WIDE, HIGH, n, pixels, quality);
            outside_show("jpg", file, length);
            read_back("jpg", 0);
        }
    }
}

static void bright(void) {
    for (int i = 0; i < WIDE * HIGH * 3; i++) light[i] = (float)(outside_random() % 1000) / 37.0f;
    length = 0;
    stbi_write_hdr_to_func(append, 0, WIDE, HIGH, 3, light);
    outside_show("hdr", file, length);
    int w, h, n;
    float *got = stbi_loadf_from_memory(file, length, &w, &h, &n, 0);
    outside_show("light", (uint8_t *)got, (size_t)w * h * n * sizeof(float));
    stbi_image_free(got);
    read_back("hdr", 3);
}

static const char *const suite[] = {
    "primary/basi0g01", "primary/basi2c08", "primary/basi3p04", "primary/basi6a08", "primary/basn0g02",
    "primary/basn3p08", "primary/basn4a08", "primary/s09i3p02", "primary/s33n3p04", "primary/tbbn3p08",
    "primary/z00n2c08", "primary/z09n2c08", "16bit/basi6a16", "16bit/basn2c16", "16bit/oi9n2c16",
    "16bit/tbwn0g16", "iphone/iphone_bgwn6a08", "corrupt/xc9n2c08", "corrupt/xcsn0g01", "corrupt/xs1n0g01",
};

static void read_suite(void) {
    for (int i = 0; i < (int)(sizeof suite / sizeof suite[0]); i++) {
        char path[500];
        snprintf(path, sizeof path, "%s/stb/tests/pngsuite/%s.png", OUTSIDE, suite[i]);
        FILE *from = fopen(path, "rb");
        if (!from) {
            printf("%s is not there\n", suite[i]);
            continue;
        }
        length = (int)fread(file, 1, ROOM, from);
        fclose(from);
        read_back(suite[i], 0);
        read_back(suite[i], 4);
        int w, h, n;
        uint16_t *deep = stbi_load_16_from_memory(file, length, &w, &h, &n, 3);
        if (deep) outside_show("deep", (uint8_t *)deep, (size_t)w * h * 6);
        stbi_image_free(deep);
    }
}

int main(int argc, char **argv) {
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        written();
        bright();
        read_suite();
    }
    return 0;
}
