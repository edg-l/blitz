// A count of bits is written out as arithmetic where the processor has no instruction for it.
// What it is made of comes after the values that use it, and the inliner copies those too.
//
// OUTPUT: 35 10 1
int printf(const char *, ...);
static int count(unsigned long x) { return __builtin_popcountl(x) + 3; }
static int both(unsigned a, unsigned b) { return __builtin_popcount(a & b) ^ __builtin_popcount(a); }
__attribute__((noinline)) int more(unsigned long x) { return count(x) + count(x >> 1) - 3; }
int main(void) {
    printf("%d %d %d\n", count(0xffffffffUL), both(0xff, 0x3) & 14, more(0) - 2);
    return 0;
}
