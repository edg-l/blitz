// SipHash and HalfSipHash of every short length.
#include "outside.h"
#include "siphash/siphash.c"
#undef cROUNDS
#undef dROUNDS
#undef ROTL
#undef U32TO8_LE
#undef U8TO32_LE
#undef SIPROUND
#undef TRACE
#include "siphash/halfsiphash.c"

int main(int argc, char **argv) {
    uint8_t input[300];
    uint8_t digest[16];
    outside_fill(input, sizeof input);
    for (int round = 0; round < argc; round++) {
        for (int length = 0; length < 200; length++) {
            siphash(input + round, length, input + 200, digest, 8);
            outside_show("sip64", digest, 8);
            siphash(input + round, length, input + 200, digest, 16);
            outside_show("sip128", digest, 16);
            halfsiphash(input + round, length, input + 200, digest, 4);
            outside_show("half32", digest, 4);
            halfsiphash(input + round, length, input + 200, digest, 8);
            outside_show("half64", digest, 8);
        }
    }
    return 0;
}
