// heatshrink's encoder and decoder, fed a few bytes at a time.
#include "outside.h"
#define HEATSHRINK_DYNAMIC_ALLOC 1
#include "heatshrink/heatshrink_encoder.c"
// Both files have their own of these.
#define output_info decoder_output_info
#define st_yield_literal decoder_st_yield_literal
#include "heatshrink/heatshrink_decoder.c"

int main(int argc, char **argv) {
    static uint8_t text[20000];
    static uint8_t packed[30000];
    static uint8_t back[20100];
    for (int round = 0; round < argc; round++) {
        outside_fill(text, sizeof text);
        heatshrink_encoder *encoder = heatshrink_encoder_alloc(10, 5);
        size_t in = 0;
        size_t out = 0;
        size_t count = 0;
        int more = 1;
        while (more) {
            if (in < sizeof text) {
                size_t step = sizeof text - in < 500 ? sizeof text - in : 500;
                heatshrink_encoder_sink(encoder, text + in, step, &count);
                in += count;
            }
            while (heatshrink_encoder_poll(encoder, packed + out, 100, &count) == HSER_POLL_MORE)
                out += count;
            out += count;
            if (in == sizeof text) more = heatshrink_encoder_finish(encoder) == HSER_FINISH_MORE;
        }
        heatshrink_encoder_free(encoder);
        outside_show("packed", packed, out);

        heatshrink_decoder *decoder = heatshrink_decoder_alloc(64, 10, 5);
        size_t length = 0;
        for (in = 0; in < out; in += count) {
            size_t taken;
            heatshrink_decoder_sink(decoder, packed + in, out - in, &taken);
            HSD_poll_res polled;
            do {
                polled = heatshrink_decoder_poll(decoder, back + length, 100, &count);
                length += count;
            } while (polled == HSDR_POLL_MORE);
            count = taken;
        }
        heatshrink_decoder_free(decoder);
        printf("back %lu %d\n", length, memcmp(back, text, sizeof text));
    }
    return 0;
}
