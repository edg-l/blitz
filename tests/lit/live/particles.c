// Particles moved by their speed and turned round at a wall, in 32-bit floats.
//
// Three arrays read and two written, with a floating-point comparison that decides a
// sign. The only kernel with `float`.

// OUTPUT: 5229
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void move(float* at, float* speed, float* push, int n, float dt) {
    for (int i = 0; i < n; i = i + 1) {
        float v = speed[i] + push[i] * dt;
        float p = at[i] + v * dt;
        if (p > (float)100.0) {
            v = (float)0.0 - v;
            p = (float)100.0;
        }
        if (p < (float)0.0) {
            v = (float)0.0 - v;
            p = (float)0.0;
        }
        speed[i] = v;
        at[i] = p;
    }
}

int main(int argc, char** argv) {
    float at[512];
    float speed[512];
    float push[512];
    int chk = 0;
    int reps = 100 * argc;
    for (int i = 0; i < 512; i = i + 1) {
        at[i] = (float)((i * 29 + argc) % 100);
        speed[i] = (float)((i * 13 & 63) - 32);
        push[i] = (float)((i * 7 & 15) - 8);
    }
    for (int r = 0; r < reps; r = r + 1) {
        move(at, speed, push, 500 + (r & 7), (float)0.125);
        chk = (chk + (int)at[r & 511] + (int)speed[(r * 3) & 255]) & 1048575;
    }
    printf("%d\n", chk);
    return 0;
}
