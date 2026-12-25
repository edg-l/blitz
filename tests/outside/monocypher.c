// Monocypher: every primitive of its main file.
#include "outside.h"
#include "monocypher/src/monocypher.c"

int main(int argc, char **argv) {
    static uint8_t text[3000];
    static uint8_t cipher[3000];
    for (int round = argc * outside_rounds(argc, argv); round > 0; round--) {
        outside_fill(text, sizeof text);
        uint8_t digest[64];
        for (size_t size = 1; size < 3000; size += 271) {
            crypto_blake2b(digest, 64, text, size);
            outside_show("blake2b", digest, 64);
            crypto_poly1305(digest, text, size, text + 99);
            outside_show("poly1305", digest, 16);
        }
        uint8_t mac[16];
        crypto_aead_lock(cipher, mac, digest, digest + 32, text, 40, text, sizeof text);
        outside_show("locked", cipher, sizeof cipher);
        outside_show("mac", mac, 16);
        int ok = crypto_aead_unlock(cipher, mac, digest, digest + 32, text, 40, cipher, 3000);
        printf("unlock %d %d\n", ok, memcmp(cipher, text, sizeof text));

        uint8_t shared[32];
        uint8_t point[32];
        crypto_x25519_public_key(point, digest);
        crypto_x25519(shared, text, point);
        outside_show("x25519", shared, 32);

        uint8_t seed[32];
        memcpy(seed, digest, 32);
        uint8_t secret[64];
        uint8_t public[32];
        uint8_t signature[64];
        crypto_eddsa_key_pair(secret, public, seed);
        crypto_eddsa_sign(signature, secret, text, 1000);
        outside_show("eddsa", signature, 64);
        printf("checks %d", crypto_eddsa_check(signature, public, text, 1000));
        text[3] ^= 1;
        printf(" %d\n", crypto_eddsa_check(signature, public, text, 1000));

        crypto_argon2_config config = {CRYPTO_ARGON2_ID, 64, 2, 1};
        crypto_argon2_inputs inputs = {text, text + 20, 16, 16};
        void *work = malloc(64 * 1024);
        crypto_argon2(digest, 32, work, config, inputs, crypto_argon2_no_extras);
        outside_show("argon2", digest, 32);
        free(work);
    }
    return 0;
}
