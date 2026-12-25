// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// `memcpy`, `memmove` and `memset` of a few bytes are loads and stores, whatever the address is
// aligned to, and also where the size is a constant only after inlining. The rest stay calls.
void *memcpy(void *to, const void *from, unsigned long size);
void *memmove(void *to, const void *from, unsigned long size);
void *memset(void *to, int value, unsigned long size);
unsigned long strlen(const char *of);
int printf(const char *format, ...);

// CHECK-LABEL: # word_at
// CHECK-NOT: call
// CHECK: ret
__attribute__((noinline)) unsigned word_at(const char *p) {
    unsigned word;
    memcpy(&word, p, sizeof word);
    return word;
}

static void copy(char *to, const char *from, unsigned long size) { memcpy(to, from, size); }

// CHECK-LABEL: # through_another
// CHECK-NOT: call
// CHECK: ret
__attribute__((noinline)) void through_another(char *to, const char *from) { copy(to, from, 11); }

// CHECK-LABEL: # lengths
// CHECK-NOT: call
// CHECK: ret
static unsigned long length(const char *of) { return strlen(of); }
__attribute__((noinline)) unsigned long lengths(void) { return length("eleven") * 100 + strlen("a\0bc" + 2) * 10 + strlen(""); }

// CHECK-LABEL: # any_size
// CHECK: call
__attribute__((noinline)) void any_size(char *to, const char *from, unsigned long size) { memcpy(to, from, size); }

// CHECK-LABEL: # two_sizes
// CHECK-NOT: call
// CHECK: ret
static inline __attribute__((always_inline)) long wide(const char *p, int width) {
    long sum = 0;
    if (width == 4) {
        int part;
        for (int i = 0; i < 4; i++) memcpy(&part, p + 4 * i, 4), sum += part * (i + 3) ^ (sum >> 2);
    } else {
        long part;
        for (int i = 0; i < 2; i++) memcpy(&part, p + 8 * i, 8), sum += part * (i + 5) ^ (sum >> 3);
    }
    for (int i = 0; i < 16; i++) sum = sum * 31 + p[i];
    return sum;
}
__attribute__((noinline)) long two_sizes(const char *p) { return wide(p, 4) ^ wide(p + 1, 8); }

static unsigned mix(const char *p, int size) {
    unsigned hash = 7;
    for (int i = 0; i < size; i++) hash = hash * 31 + (unsigned char)p[i];
    return hash;
}

char from[96], to[96];

__attribute__((noinline)) unsigned every_size(unsigned hash) {
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 0), memset(to + 80, 128, 0);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 0);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 0), 0);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 1), memset(to + 80, 129, 1);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 1);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 1), 1);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 2), memset(to + 80, 130, 2);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 2);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 2), 2);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 3), memset(to + 80, 131, 3);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 3);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 3), 3);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 4), memset(to + 80, 132, 4);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 4);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 4), 4);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 5), memset(to + 80, 133, 5);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 5);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 5), 5);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 6), memset(to + 80, 134, 6);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 6);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 6), 6);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 7), memset(to + 80, 135, 7);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 7);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 7), 7);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 8), memset(to + 80, 136, 8);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 8);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 8), 8);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 9), memset(to + 80, 137, 9);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 9);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 9), 9);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 11), memset(to + 80, 139, 11);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 11);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 11), 11);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 12), memset(to + 80, 140, 12);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 12);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 12), 12);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 15), memset(to + 80, 143, 15);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 15);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 15), 15);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 16), memset(to + 80, 144, 0);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 16);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 16), 16);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 17), memset(to + 80, 145, 1);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 17);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 17), 17);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 20), memset(to + 80, 148, 4);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 20);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 20), 20);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 24), memset(to + 80, 152, 8);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 24);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 24), 24);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 25), memset(to + 80, 153, 9);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 25);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 25), 25);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 31), memset(to + 80, 159, 15);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 31);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 31), 31);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 32), memset(to + 80, 160, 0);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 32);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 32), 32);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 33), memset(to + 80, 161, 1);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 33);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 33), 33);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 40), memset(to + 80, 168, 8);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 40);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 40), 40);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 47), memset(to + 80, 175, 15);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 47);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 47), 47);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 48), memset(to + 80, 176, 0);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 48);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 48), 48);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 49), memset(to + 80, 177, 1);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 49);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 49), 49);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 63), memset(to + 80, 191, 15);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 63);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 63), 63);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 64), memset(to + 80, 192, 0);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 64);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 64), 64);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 65), memset(to + 80, 193, 1);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 65);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 65), 65);
    hash = hash * 33 + mix(to, sizeof to);
    memset(to, 0, sizeof to), memcpy(to + 1, from + 3, 72), memset(to + 80, 200, 8);
    hash = hash * 33 + mix(to, sizeof to);
    memcpy(to, from, sizeof to), memmove(to + 5, to + 2, 72);
    hash = hash * 33 + mix(memmove(to + 1, to + 4, 72), 72);
    hash = hash * 33 + mix(to, sizeof to);
    return hash;
}

int main(void) {
    for (int i = 0; i < 96; i++) from[i] = (char)(i * 37 + 11);
    printf("%x %lx\n", word_at(from + 1), two_sizes(from + 5));
    printf("%lu\n", lengths());
    through_another(to, from + 7);
    any_size(to + 11, from, 20);
    printf("%x\n", mix(to, 40));
    printf("%x\n", every_size(1));
    char *end = memcpy(to, from, 8);
    printf("%d\n", (int)(end - to));
    return 0;
}
// OUTPUT: 9f7a5530 ce3fa60ebcb2fd36
// OUTPUT: 620
// OUTPUT: bfea114e
// OUTPUT: 4e1a7f63
// OUTPUT: 0
