// Heat spreading over a grid of doubles: each cell becomes the mean of its neighbours.
//
// Four loads around one address and one store, from one grid into another. The shape of
// most numerical code, and nothing but additions and one multiply.

// OUTPUT: 1173219
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void spread(double* to, double* from, int w, int h) {
    for (int y = 1; y < h - 1; y = y + 1) {
        for (int x = 1; x < w - 1; x = x + 1) {
            int at = y * w + x;
            to[at] = (from[at - 1] + from[at + 1] + from[at - w] + from[at + w]) * 0.25;
        }
    }
}

int main(int argc, char** argv) {
    double a[2304];
    double b[2304];
    int side = 47 + (argc & 1);
    int reps = 20 * argc;
    for (int i = 0; i < 2304; i = i + 1) {
        a[i] = (double)((i * 37 + argc) & 1023);
        b[i] = a[i];
    }
    for (int r = 0; r < reps; r = r + 1) {
        spread(b, a, side, side);
        spread(a, b, side, side);
        a[side + 1 + (r & 31)] = (double)(r & 1023);
    }
    double sum = 0.0;
    for (int i = 0; i < 2304; i = i + 1) {
        sum = sum + a[i];
    }
    printf("%d\n", (int)sum);
    return 0;
}
