// STRESS: 201934
// OUTPUT: 16882763339909000093 16791786249772493321 8432937951296663497
// EXIT: 0

extern int printf(char* fmt, ...);
void *memcpy(void *, const void *, unsigned long);
void *memmove(void *, const void *, unsigned long);
void *memset(void *, int, unsigned long);
unsigned long strlen(const char *);

typedef signed char s8;
typedef unsigned char u8;
typedef short s16;
typedef unsigned short u16;
typedef int s32;
typedef unsigned int u32;
typedef long s64;
typedef unsigned long u64;
typedef __int128 s128;
typedef unsigned __int128 u128;

__attribute__((noinline)) u64 mix(u64 h, u128 v) {
    h = (h ^ (u64)v) * 0x9e3779b97f4a7c15ul;
    h = (h ^ (u64)(v >> 64)) * 0x9e3779b97f4a7c15ul;
    return h ^ h >> 29;
}

static unsigned char m[96];
static inline __attribute__((always_inline)) void move(void *to, const void *from, u64 size, const int how) {
    if (how == 0) memcpy(to, from, size);
    else if (how == 1) memmove(to, from, size);
    else memset(to, how - 2, size);
}
static u64 length(const char *of) { return strlen(of); }

static u64 run(u128 a, s128 b, u64 c) {
    u64 h = 0;
    memset(m, 0, sizeof m);
    u32 v4 = 0;
    u64 v5 = 0;
    u64 v6 = 0;
    s32 v7 = 0;
    u64 v8 = 0;
    u128 v9 = 0;
    for (u32 i = 0; i < 6u; i++) {
        h = h * 3 + (u64)__builtin_add_overflow(((u32)b), ((u32)b), &v4);
        v5 = (u64)(((u64)v4) >> (((u32)c) & 63u) | ((u64)v4) << (-(((u32)c) & 63u) & 63u));
        v6 = (u64)__builtin_clzl(((u64)v5) | 1ul);
        if (__builtin_mul_overflow(((s32)b), ((s32)b), &v7)) {
            h = (h ^ (u64)v7) + 1;
        }
        {
            static void *to1[2] = {&&l1_0, &&l1_1};
            goto *to1[((u32)b) & 1u];
            l1_0:;
            v8 = (u64)__builtin_bswap64(((u64)v4));
            goto done1;
            l1_1:;
            v9 = ((u128)v4) >> 105;
            goto done1;
            done1:;
        }
        h = mix(h, (u128)a);
        h = mix(h, (u128)b);
        h = mix(h, (u128)c);
        h = mix(h, (u128)i);
        h = mix(h, (u128)v4);
        h = mix(h, (u128)v5);
        h = mix(h, (u128)v6);
        h = mix(h, (u128)v7);
        h = mix(h, (u128)v8);
        h = mix(h, (u128)v9);
    }
    for (u32 k = 0; k < 12u; k++) {
        u64 word;
        memcpy(&word, m + 8 * k, 8);
        h = mix(h, word);
    }
    return h;
}

int main(int argc, char** argv) {
    u64 r0 = run(((u128)16575866256301304023ul << 64 | 14229731109456283512ul), (s128)((u128)11456698900870122564ul << 64 | 2160908382954401007ul), 6851787658063378371ul);
    u64 r1 = run(((u128)9659787334212736715ul << 64 | 14721914017192836774ul), (s128)(u128)14808383177849422302ul, 9223372036854775807ul);
    u64 r2 = run(((u128)12106934103279630920ul << 64 | 18271085116562191317ul), (s128)((u128)281474976710656ul << 64 | 0ul), 17206401204421881578ul);
    printf("%lu %lu %lu\n", r0, r1, r2);
    return 0;
}
