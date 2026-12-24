// A value between two constants is one unsigned compare, and the scan that asks is a
// loop with its test at the bottom: the byte is loaded and sign-extended by one
// instruction, and `x - 48` serves the test and the sum.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # number
// CHECK: lea    {{[a-z0-9]+}},[{{[a-z0-9]+}}+{{[a-z0-9]+}}*4]
// CHECK-NEXT: lea    {{[a-z0-9]+}},[{{[a-z0-9]+}}+{{[a-z0-9]+}}*2]
// CHECK-NEXT: lea
// CHECK-NEXT: movsx  {{[a-z0-9]+}},BYTE PTR [{{[a-z0-9]+}}]
// CHECK-NEXT: sub    {{[a-z0-9]+}},0x30
// CHECK-NEXT: cmp    {{[a-z0-9]+}},0x9
// CHECK-NEXT: jbe
// OUTPUT: bcwabcwabcwabwabwawauwuwbuubcubuww 2544185
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int number(char* at) {
    int value = 0;
    while (*at >= 48 && *at <= 57) {
        value = value * 10 + (*at - 48);
        at = at + 1;
    }
    return value;
}

__attribute__((noinline)) void put(char* to, int digit) {
    *to = 48 + digit;
}

__attribute__((noinline)) int classify(int x) {
    int r = 0;
    if (x >= 0 - 5 && x < 9) {
        r = r + 1;
        printf("a");
    }
    if (x < 3 || x > 2147483646) {
        r = r + 2;
        printf("b");
    }
    if (x > 0 - 2147483647 - 1 && x <= 0) {
        r = r + 4;
        printf("c");
    }
    if (x >= 9 && x <= 2) {
        r = r + 8;
        printf("d");
    }
    return r;
}

__attribute__((noinline)) int unsigned_range(unsigned int x) {
    if (x >= 7u && x <= 4000000000u) {
        printf("u");
        return 1;
    }
    return 0;
}

__attribute__((noinline)) int wide(long x) {
    if (x > 0 - 3000000000 && x < 3000000000) {
        printf("w");
        return 1;
    }
    return 0;
}

int main(void) {
    char text[8];
    int s = 0;
    for (int i = 0; i < 7; i++) {
        put(text + i, i + 3);
    }
    text[5] = 47;
    s = s + number(text);
    text[5] = 58;
    s = s * 3 + number(text + 1);
    text[5] = 0 - 128;
    s = s * 3 + number(text + 2);
    int xs[12];
    xs[0] = 0 - 6;
    xs[1] = 0 - 5;
    xs[2] = 0;
    xs[3] = 1;
    xs[4] = 2;
    xs[5] = 3;
    xs[6] = 8;
    xs[7] = 9;
    xs[8] = 2147483647;
    xs[9] = 2147483646;
    xs[10] = 0 - 2147483647;
    xs[11] = 0 - 2147483647 - 1;
    for (int i = 0; i < 12; i++) {
        s = (s * 17 + classify(xs[i]) + unsigned_range((unsigned int)xs[i])) & 16777215;
        s = (s * 3 + wide((long)xs[i] * 2)) & 16777215;
    }
    s = s + wide(3000000000) + wide(2999999999) * 2 + wide(0 - 3000000000) * 4 + wide(0 - 2999999999) * 8;
    printf(" %d\n", s);
    return 0;
}
