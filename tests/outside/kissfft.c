// KISS FFT: transforms of sizes with every kind of factor, forth and back, of complex and of real
// numbers.
#include "outside.h"
#include "kissfft/kiss_fft.c"
#include "kissfft/kiss_fftr.c"

enum { MOST = 1200 };

int main(int argc, char **argv) {
    static const int sizes[] = {1, 2, 3, 4, 5, 8, 12, 30, 49, 64, 77, 100, 256, 360, 1000, 1024, 1155, 1200};
    static kiss_fft_cpx in[MOST], out[MOST], back[MOST];
    static float real[MOST], real_back[MOST];
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (size_t s = 0; s < sizeof sizes / sizeof *sizes; s++) {
            int size = sizes[s];
            for (int i = 0; i < size; i++) {
                in[i].r = (int)(outside_random() % 2001) - 1000;
                in[i].i = (int)(outside_random() % 2001) - 1000;
                real[i] = in[i].r;
            }
            kiss_fft_cfg forth = kiss_fft_alloc(size, 0, NULL, NULL), inverse = kiss_fft_alloc(size, 1, NULL, NULL);
            kiss_fft(forth, in, out);
            kiss_fft(inverse, out, back);
            float worst = 0;
            for (int i = 0; i < size; i++) worst = fmax(worst, fabs(back[i].r / size - in[i].r));
            // The bits of a result depend on nothing but the order of its additions.
            printf("%d: %.3f %.2f %.1f\n", size, out[0].r, out[size / 3].i, worst + 0.0);
            free(forth);
            free(inverse);
            if (size % 2 == 0) {
                kiss_fftr_cfg to = kiss_fftr_alloc(size, 0, NULL, NULL), from = kiss_fftr_alloc(size, 1, NULL, NULL);
                kiss_fftr(to, real, out);
                kiss_fftri(from, out, real_back);
                printf("real %.3f %.2f %.1f\n", out[0].r, out[size / 2].r, real_back[size / 2] / size);
                free(to);
                free(from);
            }
        }
    }
    return 0;
}
