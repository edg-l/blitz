// sha256 of B-Con's crypto-algorithms: its hash of inputs of every short length and one long one.
#include "outside.h"
#include "crypto-algorithms/sha256.c"

int main(int argc, char **argv) {
    static uint8_t input[20000];
    uint8_t digest[SHA256_BLOCK_SIZE];
    outside_fill(input, sizeof input);
    for (int round = 0; round < argc; round++) {
        for (int length = 0; length < 150; length++) {
            SHA256_CTX ctx;
            sha256_init(&ctx);
            sha256_update(&ctx, input + round, length);
            sha256_final(&ctx, digest);
            outside_show("short", digest, sizeof digest);
        }
        SHA256_CTX ctx;
        sha256_init(&ctx);
        sha256_update(&ctx, input, 17000);
        sha256_update(&ctx, input + 17000, 3000);
        sha256_final(&ctx, digest);
        outside_show("long", digest, sizeof digest);
    }
    return 0;
}
