// Zero-extending an `int` that came from truncating a `long`.
//
// `X86Trunc` narrows by ignoring the upper half, so the register still holds
// the whole 64-bit value. The 32-to-64 zero extension that follows has to clear
// that half even when the allocator gives both values one register -- `mov eax,
// eax` -- or the result is the untruncated `long`.
//
// `y` is 0x00000BAD_00012345 with argc = 1: every upper half is nonzero, and the
// low halves are what each function must return.

// OUTPUT: 74565 74565 37282
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline))
long widen_masked(long x) {
    int t = (int)(x & 0x7fffffffL);
    return (long)t;
}

__attribute__((noinline))
long widen_trunc(long x) {
    int t = (int)x;
    unsigned int u = (unsigned int)t;
    return (long)u;
}

__attribute__((noinline))
long widen_trunc_shift(long x) {
    int t = (int)(x >> 1);
    long w = (long)(t & 0x7fffffff);
    return w;
}

int main(int argc, char** argv) {
    long y = 4294967296L * (argc + 2988) + 74565;
    printf("%ld %ld %ld\n", widen_masked(y), widen_trunc(y), widen_trunc_shift(y));
    return 0;
}
