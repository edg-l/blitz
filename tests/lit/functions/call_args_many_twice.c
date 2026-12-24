// Calls with more arguments than registers, whose values go in a register at one call
// and on the stack at another, or both at one call.
// OUTPUT: 2279520 1139760.000000
// OUTPUT: 1680 136
//
// EXIT: 0

extern int printf(const char *f, ...);

__attribute__((noinline)) long sum(long p0, long p1, long p2, long p3, long p4, long p5, long p6, long p7, long p8, long p9, long p10, long p11, long p12, long p13, long p14, long p15, long p16, long p17, long p18, long p19) {
    return p0 * 1 + p1 * 2 + p2 * 3 + p3 * 4 + p4 * 5 + p5 * 6 + p6 * 7 + p7 * 8 + p8 * 9 + p9 * 10 + p10 * 11 + p11 * 12 + p12 * 13 + p13 * 14 + p14 * 15 + p15 * 16 + p16 * 17 + p17 * 18 + p18 * 19 + p19 * 20;
}

__attribute__((noinline)) double fsum(double p0, double p1, double p2, double p3, double p4, double p5, double p6, double p7, double p8, double p9, double p10, double p11, double p12, double p13, double p14, double p15, double p16, double p17, double p18, double p19) {
    return p0 * 1 + p1 * 2 + p2 * 3 + p3 * 4 + p4 * 5 + p5 * 6 + p6 * 7 + p7 * 8 + p8 * 9 + p9 * 10 + p10 * 11 + p11 * 12 + p12 * 13 + p13 * 14 + p14 * 15 + p15 * 16 + p16 * 17 + p17 * 18 + p18 * 19 + p19 * 20;
}

int main(int argc, char **argv) {
    long v0 = argc * 3l + (argc ^ 0);
    double d0 = v0 * 0.5;
    long v1 = argc * 4l + (argc ^ 1);
    double d1 = v1 * 0.5;
    long v2 = argc * 5l + (argc ^ 2);
    double d2 = v2 * 0.5;
    long v3 = argc * 6l + (argc ^ 3);
    double d3 = v3 * 0.5;
    long v4 = argc * 7l + (argc ^ 4);
    double d4 = v4 * 0.5;
    long v5 = argc * 8l + (argc ^ 5);
    double d5 = v5 * 0.5;
    long v6 = argc * 9l + (argc ^ 6);
    double d6 = v6 * 0.5;
    long v7 = argc * 10l + (argc ^ 7);
    double d7 = v7 * 0.5;
    long v8 = argc * 11l + (argc ^ 8);
    double d8 = v8 * 0.5;
    long v9 = argc * 12l + (argc ^ 9);
    double d9 = v9 * 0.5;
    long v10 = argc * 13l + (argc ^ 10);
    double d10 = v10 * 0.5;
    long v11 = argc * 14l + (argc ^ 11);
    double d11 = v11 * 0.5;
    long v12 = argc * 15l + (argc ^ 12);
    double d12 = v12 * 0.5;
    long v13 = argc * 16l + (argc ^ 13);
    double d13 = v13 * 0.5;
    long v14 = argc * 17l + (argc ^ 14);
    double d14 = v14 * 0.5;
    long v15 = argc * 18l + (argc ^ 15);
    double d15 = v15 * 0.5;
    long v16 = argc * 19l + (argc ^ 16);
    double d16 = v16 * 0.5;
    long v17 = argc * 20l + (argc ^ 17);
    double d17 = v17 * 0.5;
    long v18 = argc * 21l + (argc ^ 18);
    double d18 = v18 * 0.5;
    long v19 = argc * 22l + (argc ^ 19);
    double d19 = v19 * 0.5;
    long s = 0;
    double t = 0;
    s = s * 7 + sum(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19);
    t = t * 7 + fsum(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15, d16, d17, d18, d19);
    s = s * 7 + sum(v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v0, v1, v2, v3, v4, v5);
    t = t * 7 + fsum(d6, d7, d8, d9, d10, d11, d12, d13, d14, d15, d16, d17, d18, d19, d0, d1, d2, d3, d4, d5);
    s = s * 7 + sum(v12, v13, v14, v15, v16, v17, v18, v19, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11);
    t = t * 7 + fsum(d12, d13, d14, d15, d16, d17, d18, d19, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11);
    s = s * 7 + sum(v18, v19, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17);
    t = t * 7 + fsum(d18, d19, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15, d16, d17);
    printf("%ld %f\n", s, t);
    printf("%ld %ld\n", sum(v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3, v3), sum(v1, v2, 0, 0, 0, 0, 0, 0, v1, v2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    return 0;
}
