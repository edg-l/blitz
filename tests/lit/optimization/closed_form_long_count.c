// Trip counts past 2^31, where the count is an unsigned number and `T(T-1)/2` needs
// more bits than the counter has. The loops would take seconds, so only -O1 runs this.
//
// FLAGS: -O1

extern int printf(char* fmt, ...);

__attribute__((noinline)) unsigned int narrow(unsigned int n) {
    unsigned int t = 0;
    for (unsigned int i = 0; i < n; i = i + 1) {
        t = t + i;
    }
    return t;
}

__attribute__((noinline)) unsigned long wide(int from, int to) {
    unsigned long t = 0;
    for (int i = from; i < to; i = i + 1) {
        t = t + (unsigned long)(long)i * 3 + 1;
    }
    return t;
}

__attribute__((noinline)) unsigned int from_long(long n) {
    unsigned int t = 0;
    for (long i = 0; i < n; i = i + 1) {
        t = t + (unsigned int)i;
    }
    return t;
}

int main(int argc, char** argv) {
    int far = 2000000000 * argc;
    printf("%u\n", narrow((unsigned int)far * 2 + 1));
    printf("%lu\n", wide(0 - far, far - 7));
    printf("%u\n", from_long((long)far * 3 + 2));
    return 0;
}

// OUTPUT: 2991952896
// OUTPUT: 18446744029709551693
// OUTPUT: 3715701249
// EXIT: 0
