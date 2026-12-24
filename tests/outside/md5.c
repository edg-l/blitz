// md5 of B-Con's crypto-algorithms: its hash of inputs of every short length and one long one.
#include "outside.h"
#include "crypto-algorithms/md5.c"

int main(int argc, char **argv) {
    static uint8_t input[20000];
    uint8_t digest[MD5_BLOCK_SIZE];
    outside_fill(input, sizeof input);
    for (int round = 0; round < argc; round++) {
        for (int length = 0; length < 150; length++) {
            MD5_CTX ctx;
            md5_init(&ctx);
            md5_update(&ctx, input + round, length);
            md5_final(&ctx, digest);
            outside_show("short", digest, sizeof digest);
        }
        MD5_CTX ctx;
        md5_init(&ctx);
        md5_update(&ctx, input, 17000);
        md5_update(&ctx, input + 17000, 3000);
        md5_final(&ctx, digest);
        outside_show("long", digest, sizeof digest);
    }
    return 0;
}
