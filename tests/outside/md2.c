// md2 of B-Con's crypto-algorithms: its hash of inputs of every short length and one long one.
#include "outside.h"
#include "crypto-algorithms/md2.c"

int main(int argc, char **argv) {
    static uint8_t input[20000];
    uint8_t digest[MD2_BLOCK_SIZE];
    outside_fill(input, sizeof input);
    for (int round = 0; round < argc; round++) {
        for (int length = 0; length < 150; length++) {
            MD2_CTX ctx;
            md2_init(&ctx);
            md2_update(&ctx, input + round, length);
            md2_final(&ctx, digest);
            outside_show("short", digest, sizeof digest);
        }
        MD2_CTX ctx;
        md2_init(&ctx);
        md2_update(&ctx, input, 17000);
        md2_update(&ctx, input + 17000, 3000);
        md2_final(&ctx, digest);
        outside_show("long", digest, sizeof digest);
    }
    return 0;
}
