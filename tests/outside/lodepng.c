// LodePNG: encodes and decodes pictures of every kind of colour, whole and interlaced.
#include "outside.h"
#define LODEPNG_NO_COMPILE_CPP
#define LODEPNG_NO_COMPILE_DISK
#include "lodepng/lodepng.cpp"

enum { WIDTH = 131, HEIGHT = 67 };
static uint8_t picture[WIDTH * HEIGHT * 8];

int main(int argc, char **argv) {
    static const LodePNGColorType types[] = {LCT_GREY, LCT_RGB, LCT_GREY_ALPHA, LCT_RGBA};
    outside_fill(picture, sizeof picture);
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (int kind = 0; kind < 16; kind++) {
            LodePNGColorType type = types[kind % 4];
            unsigned depth = kind & 4 ? 16 : 8;
            LodePNGState state;
            lodepng_state_init(&state);
            state.info_raw.colortype = type;
            state.info_raw.bitdepth = depth;
            state.info_png.interlace_method = kind >> 3;
            state.encoder.filter_strategy = kind % 5;
            uint8_t *packed = NULL, *back = NULL;
            size_t size = 0;
            unsigned error = lodepng_encode(&packed, &size, picture, WIDTH, HEIGHT, &state);
            printf("%d: %u ", kind, error);
            outside_show("png", packed, size);
            unsigned width = 0, height = 0;
            error = lodepng_decode_memory(&back, &width, &height, packed, size, type, depth);
            size_t bytes = WIDTH * HEIGHT * lodepng_get_bpp(&state.info_raw) / 8;
            printf("%u %ux%u %d\n", error, width, height, error ? 0 : memcmp(back, picture, bytes));
            free(back);
            back = NULL;
            error = lodepng_decode32(&back, &width, &height, packed, size);
            outside_show("as rgba", back, width * height * 4ul);
            free(back);
            packed[size / 2] ^= 1;
            printf("broken %u\n", lodepng_decode32(&back, &width, &height, packed, size));
            free(back);
            free(packed);
            lodepng_state_cleanup(&state);
        }
    }
    return 0;
}
