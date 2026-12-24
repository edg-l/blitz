// The other files of B-Con's crypto-algorithms, by the tests that come with them. The one of
// base64 compares a buffer it never ends, so it is left out.
#include "outside.h"
#include "crypto-algorithms/arcfour.c"
#include "crypto-algorithms/base64.c"
#include "crypto-algorithms/blowfish.c"
#include "crypto-algorithms/des.c"
// The header guards itself with a name it misspells.
#define DES_H
#define main arcfour_main
#include "crypto-algorithms/arcfour_test.c"
#undef main
#define main blowfish_main
#include "crypto-algorithms/blowfish_test.c"
#undef main
#define main des_main
#include "crypto-algorithms/des_test.c"
#undef main

int main(int argc, char **argv) {
    static uint8_t input[8192];
    static uint8_t output[12000];
    outside_fill(input, sizeof input);
    for (int round = 0; round < argc; round++) {
        printf("tests %d%d%d\n", rc4_test(), blowfish_test(), des_test());
        size_t size = base64_encode(input, output, sizeof input, 1);
        outside_show("base64", output, size);
        size = base64_decode(output, output, size);
        printf("back %lu %d\n", size, memcmp(output, input, sizeof input));
        BLOWFISH_KEY keys;
        blowfish_key_setup(input, &keys, 16);
        BYTE schedule[3][16][6];
        three_des_key_setup(input + round, schedule, DES_ENCRYPT);
        for (int i = 0; i + 8 <= 8192; i += 8) {
            blowfish_encrypt(input + i, output + i, &keys);
            three_des_crypt(output + i, output + i, schedule);
        }
        outside_show("blocks", output, 8192);
    }
    return 0;
}
