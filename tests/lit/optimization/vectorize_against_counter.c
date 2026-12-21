// An array walked against the loop's counter: `c[15 - i]` counting up, and
// `a[2 * (7 - i)]` counting down. A vector's lanes hold ascending counter
// values, so its elements would be in the opposite order in memory, and a load
// from the first one would run past the end of the array.

// OUTPUT: 16 9 1
// OUTPUT: 226 101 1
// OUTPUT: 680
// OUTPUT: 0 12 28 4
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int a[16];
    int b[16];
    int c[16];
    for (int i = 0; i < 16; i = i + 1) {
        a[i] = i + argc / argc;
        b[i] = i * i;
    }
    for (int i = 0; i < 16; i = i + 1) {
        c[15 - i] = a[i];
    }
    printf("%d %d %d\n", c[0], c[7], c[15]);
    for (int i = 0; i < 16; i = i + 1) {
        c[i] = b[15 - i] + 1;
    }
    printf("%d %d %d\n", c[0], c[5], c[15]);
    int s = 0;
    for (int i = 0; i < 16; i = i + 1) {
        s = s + a[i] * (15 - i);
    }
    printf("%d\n", s);
    for (int i = 0; i < 16; i = i + 1) {
        a[i] = i * 2;
    }
    for (int i = 7; i >= 0; i = i - 1) {
        c[i] = a[2 * (7 - i)];
    }
    printf("%d %d %d %d\n", c[7], c[4], c[0], c[6]);
    return 0;
}
