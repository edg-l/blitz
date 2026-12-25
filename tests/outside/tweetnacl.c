// TweetNaCl: hashing, a shared key, a box and a signature.
#include "outside.h"
#include "tweetnacl/tweetnacl.c"

void randombytes(uint8_t *to, unsigned long long size) {
    for (size_t i = 0; i < size; i++) to[i] = outside_random();
}

// The two functions the file has in comments.
int crypto_box_keypair(u8 *y, u8 *x) {
    randombytes(x, 32);
    return crypto_scalarmult_base(y, x);
}

int crypto_sign_keypair(u8 *pk, u8 *sk) {
    u8 d[64];
    gf p[4];
    randombytes(sk, 32);
    crypto_hash(d, sk, 32);
    d[0] &= 248;
    d[31] &= 127;
    d[31] |= 64;
    scalarbase(p, d);
    pack(pk, p);
    for (int i = 0; i < 32; i++) sk[32 + i] = pk[i];
    return 0;
}

int main(int argc, char **argv) {
    static uint8_t text[1200];
    static uint8_t cipher[1200];
    static uint8_t plain[1200];
    unsigned long long size;
    for (int round = argc * outside_rounds(argc, argv); round > 0; round--) {
        outside_fill(text, sizeof text);
        uint8_t digest[64];
        crypto_hash(digest, text, sizeof text);
        outside_show("sha512", digest, 64);

        uint8_t pk[2][32];
        uint8_t sk[2][32];
        crypto_box_keypair(pk[0], sk[0]);
        crypto_box_keypair(pk[1], sk[1]);
        outside_show("public", pk[1], 32);
        memset(text, 0, 32);
        crypto_box(cipher, text, sizeof text, digest, pk[1], sk[0]);
        outside_show("box", cipher, sizeof cipher);
        printf("opens %d", crypto_box_open(plain, cipher, sizeof cipher, digest, pk[0], sk[1]));
        printf(" %d", memcmp(plain, text, sizeof text));
        cipher[500] ^= 1;
        printf(" %d\n", crypto_box_open(plain, cipher, sizeof cipher, digest, pk[0], sk[1]));

        uint8_t signer[32];
        uint8_t secret[64];
        crypto_sign_keypair(signer, secret);
        crypto_sign(cipher, &size, text, 900, secret);
        outside_show("signed", cipher, size);
        printf("checks %d", crypto_sign_open(plain, &size, cipher, 964, signer));
        cipher[70] ^= 4;
        printf(" %d\n", crypto_sign_open(plain, &size, cipher, 964, signer));
    }
    return 0;
}
