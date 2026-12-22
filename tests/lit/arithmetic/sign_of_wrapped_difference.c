// The sign of a difference that wrapped. `d < 0` is not `a < b` there, though
// `d == 0` is `a == b`.
// OUTPUT: 1073741834
// OUTPUT: 6 1 3

int printf(char* f, ...);
__attribute__((noinline)) int f(unsigned a, unsigned b) { int d = (int)(a - b); int r = 0; if (d < 0) { r = 1; } if (d != 0) { r = r + 2; } if (d > 0) { r = r + 4; } return r; }
__attribute__((noinline)) int g(unsigned a, unsigned b) { int d = (int)(a - b); if (d > 0) { printf("%d\n", d); return 1; } return 2; }
__attribute__((noinline)) int h(int n) { int r = 0; unsigned u = n; do { u = u - 7; r = r + 1; } while ((int)u >= 0); return r; }
int main() { unsigned x = 2147483658; unsigned y = 1073741824; int m = -2147483647; printf("%d %d %d\n", f(x, y), g(x, y), h(m) & 7); return 0; }
