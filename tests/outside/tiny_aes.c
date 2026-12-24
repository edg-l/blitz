// tiny-AES-c, there and back.
#include "outside.h"
#include "tiny-aes/aes.c"

int main(int argc, char **argv) {
    static uint8_t data[4096];
    outside_fill(data, sizeof data);
    for (int round = 0; round < argc; round++) {
        struct AES_ctx ctx;
        AES_init_ctx_iv(&ctx, data + round, data + 64);
        AES_CBC_encrypt_buffer(&ctx, data, sizeof data);
        outside_show("cbc", data, sizeof data);
        AES_ctx_set_iv(&ctx, data + 64);
        AES_CBC_decrypt_buffer(&ctx, data, sizeof data);
        outside_show("back", data, sizeof data);
        AES_CTR_xcrypt_buffer(&ctx, data, sizeof data);
        outside_show("ctr", data, sizeof data);
        AES_ECB_decrypt(&ctx, data);
        AES_ECB_encrypt(&ctx, data + 16);
        outside_show("ecb", data, 32);
    }
    return 0;
}
