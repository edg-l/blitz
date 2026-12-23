// CRC-32 a bit at a time, without a table.
//
// One chain through every bit of the input: test the low bit, shift, and xor a constant
// or not. A branch would be wrong half the time.

// OUTPUT: 1956668701
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) unsigned int crc(unsigned char* data, int n) {
    unsigned int c = 4294967295u;
    for (int i = 0; i < n; i = i + 1) {
        c = c ^ data[i];
        for (int k = 0; k < 8; k = k + 1) {
            if (c & 1) {
                c = (c >> 1) ^ 3988292384u;
            } else {
                c = c >> 1;
            }
        }
    }
    return ~c;
}

int main(int argc, char** argv) {
    unsigned char data[512];
    unsigned int chk = 0;
    int reps = 20 * argc;
    for (int i = 0; i < 512; i = i + 1) {
        data[i] = (i * 73 + argc) & 255;
    }
    for (int r = 0; r < reps; r = r + 1) {
        chk = chk ^ crc(data, 480 + (r & 31));
        data[r & 511] = chk & 255;
    }
    printf("%u\n", chk);
    return 0;
}
