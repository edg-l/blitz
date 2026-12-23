// The sieve of Eratosthenes over an array of bytes, then a count of what is left.
//
// The inner loop only stores, at a stride that changes with every prime.

// OUTPUT: 6162
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int primes(unsigned char* composite, int n) {
    for (int i = 0; i < n; i = i + 1) {
        composite[i] = 0;
    }
    int count = 0;
    for (int i = 2; i < n; i = i + 1) {
        if (composite[i] == 0) {
            count = count + 1;
            for (int j = i * i; j < n; j = j + i) {
                composite[j] = 1;
            }
        }
    }
    return count;
}

int main(int argc, char** argv) {
    unsigned char composite[8192];
    int chk = 0;
    int reps = 6 * argc;
    for (int r = 0; r < reps; r = r + 1) {
        chk = (chk + primes(composite, 8192 - ((argc + r) & 255))) & 1048575;
    }
    printf("%d\n", chk);
    return 0;
}
