// Long multiplication of numbers held in 32-bit digits.
//
// The heart of any big-number library: a widening multiply, two 64-bit additions and a
// carry that each digit hands to the next.

// OUTPUT: 1522011824
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void multiply(unsigned int* out, unsigned int* a, unsigned int* b, int n) {
    for (int i = 0; i < 2 * n; i = i + 1) {
        out[i] = 0;
    }
    for (int i = 0; i < n; i = i + 1) {
        unsigned long carry = 0;
        unsigned long digit = a[i];
        for (int j = 0; j < n; j = j + 1) {
            unsigned long t = digit * b[j] + out[i + j] + carry;
            out[i + j] = (unsigned int)t;
            carry = t >> 32;
        }
        out[i + n] = (unsigned int)carry;
    }
}

int main(int argc, char** argv) {
    unsigned int a[32];
    unsigned int b[32];
    unsigned int out[64];
    unsigned int chk = 0;
    int reps = 150 * argc;
    for (int i = 0; i < 32; i = i + 1) {
        a[i] = (unsigned int)(i + argc) * 2654435769u;
        b[i] = (unsigned int)(i * 3 + argc) * 1103515245u;
    }
    for (int r = 0; r < reps; r = r + 1) {
        int n = 25 + (r & 7);
        multiply(out, a, b, n);
        chk = chk ^ out[n] ^ out[2 * n - 1];
        a[r & 31] = chk;
    }
    printf("%u\n", chk);
    return 0;
}
