// STRESS: 134957
// OUTPUT: 12137656145627900990 16906370842817952047 15373631397974832978
// EXIT: 0

extern int printf(char* fmt, ...);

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

__attribute__((noinline)) u64 run(u128 a, s128 b, u64 c) {
    u64 h = 0;
    u64 v4 = 0;
    u64 v5 = 0;
    s16 v6 = 0;
    for (u32 i = 0; i < 4u; i++) {
        c = (u64)((s64)((u64)b) >> 52);
        v4 = (((s64)b) < ((s64)c)) ? ((u64)a) : ((u64)(u128)8ul);
        v5 = (u64)((u128)((u64)b) * ((u64)c));
        h = h * 3 + (u64)__builtin_sub_overflow(((s16)v4), ((s16)i), &v6);
        h = mix(h, (u128)a);
        h = mix(h, (u128)b);
        h = mix(h, (u128)c);
        h = mix(h, (u128)i);
        h = mix(h, (u128)v4);
        h = mix(h, (u128)v5);
        h = mix(h, (u128)v6);
    }
    return h;
}

int main(int argc, char** argv) {
    u64 r0 = run(((u128)6105454735644437139ul << 64 | 11691132320776257979ul), (s128)(u128)14732590608741166725ul, 18446744073709551615ul);
    u64 r1 = run(((u128)3382929387683504112ul << 64 | 8545242493800411735ul), (s128)(u128)168ul, 9223372036854775807ul);
    u64 r2 = run(((u128)17016906788180097393ul << 64 | 12871260220637491458ul), (s128)(u128)12263181228252191235ul, 8388608ul);
    printf("%lu %lu %lu\n", r0, r1, r2);
    return 0;
}
