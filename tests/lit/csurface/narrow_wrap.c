// Arithmetic that wraps when stored back into a narrow type.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main(int argc, char** argv) {
    unsigned short us = 65535;
    us = us + argc;
    printf("%d\n", us);
    short s = 32767;
    s = s + argc;
    printf("%d\n", s);
    unsigned char bytes[4];
    for (int i = 0; i < 4; i++) { bytes[i] = 200 + i * 20; }
    int sum = 0;
    for (int i = 0; i < 4; i++) { sum += bytes[i]; }
    printf("%d %d\n", sum, bytes[3]);
    char cs[3];
    cs[0] = 100; cs[1] = 100; cs[2] = cs[0] + cs[1];
    printf("%d\n", cs[2]);
    unsigned char h = 0;
    for (int i = 0; i < 300; i++) { h = h * 31 + i; }
    printf("%d\n", h);
    unsigned short hs = 1;
    for (int i = 0; i < 50; i++) { hs = hs * 3 + 7; }
    printf("%d\n", hs);
    int mix = (unsigned char)-1 + (signed char)-1 + (unsigned short)-1 + (short)-1;
    printf("%d\n", mix);
    unsigned u = 0;
    u = u - 1;
    unsigned long ul = u;
    printf("%lu\n", ul);
    long l = (int)u;
    printf("%ld\n", l);
    printf("%d\n", (unsigned char)(bytes[0] + bytes[1]));
    return 0;
}

// OUTPUT: 0
// OUTPUT: -32768
// OUTPUT: 664 4
// OUTPUT: -56
// OUTPUT: 150
// OUTPUT: 33029
// OUTPUT: 65788
// OUTPUT: 4294967295
// OUTPUT: -1
// OUTPUT: 164
// EXIT: 0
