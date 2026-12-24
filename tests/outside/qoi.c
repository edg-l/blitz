// QOI on a picture with flat areas, gradients and noise, there and back.
#include "outside.h"
#define QOI_IMPLEMENTATION
#define QOI_NO_STDIO
#include "qoi/qoi.h"

int main(int argc, char **argv) {
    static uint8_t pixels[120 * 90 * 4];
    for (int round = 0; round < argc; round++) {
        for (int y = 0; y < 90; y++) {
            for (int x = 0; x < 120; x++) {
                uint8_t *p = pixels + (y * 120 + x) * 4;
                p[0] = y < 30 ? 200 : x + round;
                p[1] = y < 30 ? 10 : x + y;
                p[2] = y > 70 ? outside_random() : 77;
                p[3] = x > 100 ? 128 : 255;
            }
        }
        for (int channels = 3; channels <= 4; channels++) {
            qoi_desc desc = {.width = 120, .height = 90, .channels = channels, .colorspace = 1};
            qoi_desc found;
            int size;
            void *packed = qoi_encode(pixels, &desc, &size);
            outside_show("packed", packed, size);
            void *back = qoi_decode(packed, size, &found, 0);
            outside_show("back", back, 120 * 90 * channels);
            printf("%u %u %d %d %d\n", found.width, found.height, found.channels,
                   found.colorspace, memcmp(back, pixels, 120 * 90 * channels));
            free(packed);
            free(back);
        }
    }
    return 0;
}
