// OUTPUT: 0 -1 -1 0 0 0 -1 0
// EXIT: 0
// `-(a < b)` is the carry flag spread over a register. `-(a == b)` reads the flags of the
// same comparison and is not.
extern int printf(char* fmt, ...);
__attribute__((noinline)) int equal(unsigned a, unsigned b, int* below) {
    *below = 0 - (a < b);
    return 0 - (a == b);
}
__attribute__((noinline)) int differ(unsigned a, unsigned b, int* below) {
    *below = 0 - (a < b);
    return 0 - (a != b);
}
int main() {
    int w = 0;
    int x = 0;
    int y = 0;
    int z = 0;
    int e = equal(6, 12, &w);
    int f = equal(7, 7, &x);
    int g = differ(5, 5, &y);
    int h = differ(9, 2, &z);
    printf("%d %d %d %d %d %d %d %d\n", e, w, f, x, g, y, h, z);
    return 0;
}
