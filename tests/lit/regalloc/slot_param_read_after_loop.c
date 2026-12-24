// Values a loop carries in stack slots, read after it as the last round had them.
//
// The round's last block passes each one's next value back to the loop's start. That store
// belongs to the way back alone: the way out reads what the slot held before it.
//
// OUTPUT: 22468995 41671793 8142968
//
// EXIT: 0
extern int printf(const char *format, ...);

__attribute__((noinline)) long walk(const unsigned char *p, const int *q, long n, long limit) {
    long a = n, b = n + 1, c = n + 2, d = n + 3, e = n + 4, f = n + 5, g = n + 6, h = n + 7;
    long total = 0, left = n, seen;
    do {
        seen = *p++ + *q++;
        for (long i = 0; i < 3; i++) {
            total += (a ^ b) + (c ^ d) + (e ^ f) + (g ^ h) + i * seen;
            a += b; b += c; c += d; d += e; e += f; f += g; g += h; h += seen;
        }
        left -= seen;
    } while (left > 0 && --limit >= 0);
    return total + *p * 1000003L + *q * 7919L + left + limit + a + b + c + d + e + f + g + h;
}

int main(void) {
    unsigned char bytes[24];
    int words[24];
    for (int i = 0; i < 24; i++) {
        bytes[i] = i * 7 + 1;
        words[i] = i * 13 + 5;
    }
    printf("%ld %ld %ld\n", walk(bytes, words, 40, 20), walk(bytes, words, 900, 3), walk(bytes, words, 1, 1));
    return 0;
}
