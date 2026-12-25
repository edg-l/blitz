// minimp3, without its SSE code: decodes some of the test files it comes with.
#include "outside.h"
#define MINIMP3_IMPLEMENTATION
#define MINIMP3_NO_SIMD
#include "minimp3/minimp3.h"

static const char *files[] = {
    "l1-fl4", "l2-fl10", "l2-test32", "l3-he_mode", "l3-compl", "l3-si_block", "l3-test46", "M2L3_compl24",
};

int main(int argc, char **argv) {
    static uint8_t input[200000];
    static mp3d_sample_t samples[MINIMP3_MAX_SAMPLES_PER_FRAME];
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (int i = 0; i < (int)(sizeof(files) / sizeof(files[0])); i++) {
            char path[300];
            snprintf(path, sizeof path, "%s/minimp3/vectors/%s.bit", OUTSIDE, files[i]);
            FILE *file = fopen(path, "rb");
            if (!file) return 1;
            int size = fread(input, 1, sizeof input, file);
            fclose(file);
            mp3dec_t decoder;
            mp3dec_init(&decoder);
            int frames = 0;
            uint32_t digest = 0;
            for (int at = 0; at < size;) {
                mp3dec_frame_info_t info;
                int count = mp3dec_decode_frame(&decoder, input + at, size - at, samples, &info);
                if (info.frame_bytes == 0) break;
                for (int k = 0; k < count * info.channels; k++) digest = digest * 31 + samples[k];
                frames += count > 0;
                at += info.frame_bytes;
            }
            printf("%s: %d frames, %u\n", files[i], frames, digest);
        }
    }
    return 0;
}
