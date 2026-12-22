// A subtraction and a comparison of the same 32-bit values, with a call between.
// The comparison is made again after the call, and has to stay 32 bits wide: the
// registers hold anything above that.
// OUTPUT: 47 953

int printf(char* f, ...);
__attribute__((noinline)) int id(int a) { return a; }
__attribute__((noinline)) int f(int a, int b) {
    int d = id(a - b);
    if (a >= b) { return d; }
    return d + 1000;
}
int main() { printf("%d %d\n", f(32, -15), f(-15, 32)); return 0; }
