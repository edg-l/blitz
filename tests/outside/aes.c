// The AES of B-Con's crypto-algorithms: its own tests, and the modes on longer input.
#include "outside.h"
#include "crypto-algorithms/aes.c"
#define main aes_main
#include "crypto-algorithms/aes_test.c"
#undef main

int main(int argc, char **argv) {
    static uint8_t input[4096];
    static uint8_t output[4096];
    outside_fill(input, sizeof input);
    for (int round = 0; round < argc; round++) {
        printf("tests %d\n", aes_test());
        for (int bits = 128; bits <= 256; bits += 64) {
            WORD schedule[60];
            aes_key_setup(input + round, schedule, bits);
            aes_encrypt_cbc(input, sizeof input, output, schedule, bits, input + 100);
            outside_show("cbc", output, sizeof output);
            aes_encrypt_ctr(input, sizeof input, output, schedule, bits, input + 100);
            outside_show("ctr", output, sizeof output);
        }
    }
    return 0;
}
