// FastLZ at both levels, there and back.
#include "outside.h"
#include "fastlz/fastlz.c"

int main(int argc, char **argv) {
    static uint8_t text[60000];
    static uint8_t packed[70000];
    static uint8_t back[60000];
    for (int round = 0; round < argc; round++) {
        outside_fill(text, sizeof text);
        for (int level = 1; level <= 2; level++) {
            int size = fastlz_compress_level(level, text, sizeof text, packed);
            outside_show("packed", packed, size);
            int length = fastlz_decompress(packed, size, back, sizeof back);
            printf("back %d %d\n", length, memcmp(back, text, sizeof text));
        }
    }
    return 0;
}
