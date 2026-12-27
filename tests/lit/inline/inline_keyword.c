// The word `inline` makes room for a larger body. `plain` has the same body and stays a call.

// OUTPUT: 11d881d9c7c 11d881d9c7c
// OUTPUT: 44fcf55bd35595b4 44fcf55bd35595b4
// OUTPUT: 2c8bc0c2af333d81 2c8bc0c2af333d81
// OUTPUT: aec459af8d53efc5 aec459af8d53efc5
// OUTPUT: 13
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// CHECK-LABEL: # of_hinted
// CHECK-NOT: call
// CHECK-LABEL: # of_plain
// CHECK: call
// CHECK: call

extern int printf(char* fmt, ...);

static inline unsigned long hinted(const unsigned char* p, int n, unsigned long seed) {
    unsigned long h = seed;
    while (n >= 4) { h = (h ^ p[0]) * 1099511628211ul + p[1]; h = (h << 7 | h >> 57) ^ p[2]; h = h * 31ul + p[3]; h ^= h >> 29; p += 4; n -= 4; }
    if (n >= 2) { h = (h + p[0]) * 40503ul ^ p[1]; h ^= h >> 17; p += 2; n -= 2; }
    if (n) { h = (h ^ *p) * 2654435761ul; h += h << 5; }
    return h ^ h >> 32;
}

static unsigned long plain(const unsigned char* p, int n, unsigned long seed) {
    unsigned long h = seed;
    while (n >= 4) { h = (h ^ p[0]) * 1099511628211ul + p[1]; h = (h << 7 | h >> 57) ^ p[2]; h = h * 31ul + p[3]; h ^= h >> 29; p += 4; n -= 4; }
    if (n >= 2) { h = (h + p[0]) * 40503ul ^ p[1]; h ^= h >> 17; p += 2; n -= 2; }
    if (n) { h = (h ^ *p) * 2654435761ul; h += h << 5; }
    return h ^ h >> 32;
}

// Each of the ways to write it, and one behind the type.
static __inline__ int first(int x) { return x + 1; }
static int __inline second(int x) { return x * 3; }

__attribute__((noinline)) unsigned long of_hinted(const unsigned char* p, int n) {
    return hinted(p, n, 5ul) + hinted(p + 1, n - 1, 9ul);
}

__attribute__((noinline)) unsigned long of_plain(const unsigned char* p, int n) {
    return plain(p, n, 5ul) + plain(p + 1, n - 1, 9ul);
}

int main(void) {
    unsigned char text[23];
    for (int i = 0; i < 23; i++) { text[i] = i * 37 + 11; }
    for (int n = 1; n < 23; n += 7) { printf("%lx %lx\n", of_hinted(text, n), of_plain(text, n)); }
    printf("%d\n", first(second(4)));
    return 0;
}
