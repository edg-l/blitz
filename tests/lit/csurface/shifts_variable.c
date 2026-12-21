// Shifts by a variable count at every width and signedness.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main(int argc, char** argv) {
    long acc = 0;
    for (int s = 0; s < 64; s++) {
        unsigned long u = 0xfedcba9876543210;
        long v = -1234567890123;
        acc = acc ^ (long)(u >> s) ^ (v >> s) ^ (long)(u << s);
    }
    printf("%ld\n", acc);
    int iacc = 0;
    for (int s = 0; s < 32; s++) {
        unsigned x = 0xdeadbeef;
        int y = -123456;
        iacc = iacc ^ (int)(x >> s) ^ (y >> s) ^ (int)(x << s);
    }
    printf("%d\n", iacc);
    unsigned char c = 0x81;
    int sh = argc + 2;
    printf("%d %d\n", c << sh, c >> 1);
    char sc = -127;
    printf("%d\n", sc >> sh);
    short ss = -300;
    printf("%d %d\n", ss >> sh, ss << sh);
    long one = 1;
    printf("%ld\n", one << (sh * 10));
    return 0;
}

// OUTPUT: -81984594211386724
// OUTPUT: -559088326
// OUTPUT: 1032 64
// OUTPUT: -16
// OUTPUT: -38 -2400
// OUTPUT: 1073741824
// EXIT: 0
