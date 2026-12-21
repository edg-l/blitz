// `x / x` names one value as both operands of `idiv`. The dividend belongs in
// RAX and the divisor may not be there, so the value cannot stay in RAX across
// the division even when it dies in it.

// OUTPUT: 16 9 1
// OUTPUT: 25
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int a[16];
    int one = argc / argc;
    for (int i = 0; i < 16; i = i + 1) {
        a[i] = 16 - i + argc / argc - one;
    }
    printf("%d %d %d\n", a[0], a[7], a[15]);
    unsigned u = argc + 3;
    printf("%d\n", 25 * (u / u) + argc % argc);
    return 0;
}
