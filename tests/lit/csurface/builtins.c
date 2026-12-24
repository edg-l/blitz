// Counting zeros, and gcc's names for functions of the C library.
// OUTPUT: 0 29 0 61 2, 5 24 10 51 7, 10 19 20 41 12, 15 14 30 31 17, 20 9 40 21 22, 25 4 50 11 27, 30 1 60 3 30, 
// OUTPUT: 4 63 10036154623
// OUTPUT: aaaabaaaaaaaaaaaaaa 0 7
//
// EXIT: 0
extern int printf(const char *format, ...);

__attribute__((noinline)) int low(unsigned x) { return __builtin_ctz(x); }
__attribute__((noinline)) int high(unsigned x) { return __builtin_clz(x); }
__attribute__((noinline)) int low_long(unsigned long x) { return __builtin_ctzll(x); }
__attribute__((noinline)) int high_long(unsigned long x) { return __builtin_clzl(x); }
__attribute__((noinline)) int log2(unsigned long x) { return 63 - __builtin_clzll(x); }

// Holds more values across the counts than there are registers to spare.
__attribute__((noinline)) long mix(const unsigned *v, int n) {
    long a = 0, b = 1, c = 2, d = 3;
    for (int i = 0; i < n; i++) {
        unsigned x = v[i] | 1u << 20;
        a += __builtin_ctz(x) * b;
        b ^= __builtin_clz(x) + c;
        c += a >> __builtin_ctz(x);
        if (__builtin_clz(x) < __builtin_ctz(x)) d += c;
    }
    return a + b * 3 + c * 5 + d * 7;
}

__attribute__((noinline)) int kind(int n) {
    switch (n & 3) {
    case 0: return 5;
    case 1: return 6;
    case 2: return 7;
    case 3: return 8;
    }
    __builtin_unreachable();
}

int main() {
    unsigned values[40];
    for (int i = 0; i < 40; i++) values[i] = i * 2654435761u;
    for (int i = 0; i < 32; i += 5) {
        unsigned x = 5u << i | 1u << i;
        printf("%d %d %d %d %d, ", low(x), high(x), low_long((unsigned long)x << i), high_long((unsigned long)x << i), log2(x));
    }
    printf("\n%d %d %ld\n", __builtin_ctz(48), __builtin_clzll(1), mix(values, 40));
    char from[20], to[20];
    __builtin_memset(from, 'a', 19);
    from[19] = 0;
    from[3] = 'b';
    __builtin_memcpy(to, from, 20);
    __builtin_memmove(to + 1, to, 10);
    printf("%s %d %d\n", to, __builtin_memcmp(from, to, 3), kind(6));
    return 0;
}
