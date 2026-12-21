// Unsigned integers convert to and from float and double by value (C17
// 6.3.1.4, 6.3.1.5), not by their bits read as signed.
//
// tinyc lowered every integer-float conversion with the signed IR ops, so
// `(double)4000000000u` printed -294967296 and `(float)(unsigned char)250`
// printed -6. x86-64 has no unsigned conversion before AVX-512, so the builder
// expands one: `FunctionBuilder::uint_to_float` and `float_to_uint`. `sweep`
// checks rounding at the 2^53, 2^63 and 2^64 boundaries against the reference
// compiler, through a checksum. Found by probing the C surface against cc.

extern int printf(char* fmt, ...);

int fixed(int argc) {
    unsigned u = 4000000000u - argc;
    unsigned long ul = 18000000000000000000ul - argc;
    unsigned char uc = 250 - argc;
    unsigned short us = 65000 - argc;
    printf("%f %f\n", (double)u, (float)u);
    printf("%f %f\n", (double)ul, (float)ul);
    printf("%f %f\n", (double)uc, (float)us);
    double big = 10000000000000000000.0 + argc;
    printf("%lu\n", (unsigned long)big);
    double mid = 3000000000.0 + argc;
    printf("%u\n", (unsigned)mid);
    float fb = 3000000000.0f;
    printf("%u\n", (unsigned)fb);
    double d = u;
    printf("%f\n", d);
    return 0;
}

unsigned long mix(unsigned long x) {
    x = x ^ (x >> 31);
    x = x * 0x7fb5d329728ea185;
    x = x ^ (x >> 27);
    return x;
}
int sweep(int argc) {
    unsigned long seed = argc;
    unsigned long acc = 0;
    double dacc = 0.0;
    for (int i = 0; i < 4000; i++) {
        unsigned long r = mix(seed + i);
        int shift = i % 64;
        unsigned long v = r >> shift;
        if (i % 7 == 0) { v = v | 0x8000000000000000; }
        if (i % 11 == 0) { v = 0xffffffffffffffff - (i % 5); }
        if (i % 13 == 0) { v = 0x8000000000000000 + (r & 0xfff); }
        if (i % 17 == 0) { v = 9007199254740993 + (r & 3); }
        double d = v;
        float f = v;
        unsigned long back = d;
        unsigned long backf = f;
        unsigned u = v;
        double du = u;
        float fu = u;
        unsigned ub = du;
        acc = acc ^ (back + backf * 3 + ub * 5) ^ (unsigned long)(fu);
        dacc = dacc + d / 1e18 + f / 1e18 + du;
    }
    printf("%lu %.3f\n", acc, dacc);
    return 0;
}

int main(int argc, char** argv) {
    fixed(argc);
    sweep(argc);
    return 0;
}

// OUTPUT: 3999999999.000000 4000000000.000000
// OUTPUT: 18000000000000000000.000000 18000000404716257280.000000
// OUTPUT: 249.000000 64999.000000
// OUTPUT: 10000000000000000000
// OUTPUT: 3000000001
// OUTPUT: 3000000000
// OUTPUT: 3999999999.000000
// OUTPUT: 13121744162465281310 4973146446887.344
// EXIT: 0
