// The integer promotions on char and short operands (C17 6.3.1.1).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
int main() {
    char c = -1;
    unsigned char uc = 255;
    short s = -2;
    unsigned short us = 65535;
    printf("%d %d %d %d\n", c, uc, s, us);
    printf("%d %d\n", c + uc, s * us);
    printf("%d\n", uc << 23 >> 23);
    printf("%d\n", (char)200);
    printf("%d\n", (unsigned char)-3);
    printf("%d\n", (short)70000);
    printf("%d\n", (unsigned short)-1);
    unsigned char a = 200;
    unsigned char b = 100;
    printf("%d\n", a + b);
    unsigned char sum = a + b;
    printf("%d\n", sum);
    char d = 100;
    char e = d + d;
    printf("%d\n", e);
    printf("%d\n", ~uc);
    printf("%d\n", -uc);
    return 0;
}

// OUTPUT: -1 255 -2 65535
// OUTPUT: 254 -131070
// OUTPUT: 255
// OUTPUT: -56
// OUTPUT: 253
// OUTPUT: 4464
// OUTPUT: 65535
// OUTPUT: 300
// OUTPUT: 44
// OUTPUT: -56
// OUTPUT: -256
// OUTPUT: -255
// EXIT: 0
