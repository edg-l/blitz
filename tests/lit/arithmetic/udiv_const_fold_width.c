// Unsigned division and remainder of constants fold over the type's width.
//
// A 32-bit constant is held sign-extended to 64 bits, so `4294967289u` arrives
// at the folder as -7. Divided as a u64 that is 0x7ffffffffffffffc, whose low
// half is 0xfffffffc: the program printed 4294967292 where C has 2147483644,
// at both levels, since constant folding runs at both. Found by probing the C
// surface against cc.

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    unsigned a = 4294967289u;
    printf("%u %u\n", a / 2, a % 2);
    printf("%u %u\n", a / 10, a % 10);
    printf("%u\n", 4294967295u / 3);
    unsigned long b = 18446744073709551609u;
    printf("%lu %lu\n", b / 2, b % 10);
    return 0;
}

// OUTPUT: 2147483644 1
// OUTPUT: 429496728 9
// OUTPUT: 1431655765
// OUTPUT: 9223372036854775804 9
// EXIT: 0
