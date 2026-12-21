// Integer and character constants have the types C17 6.4.4.1 and 6.4.4.4 give
// them.
//
// tinyc used to type a literal by magnitude and the `u` suffix alone, which was
// silently wrong three ways: a hex constant past INT_MAX is `unsigned int`, not
// `long`, so `-1 < 0x80000000` is false; an `L` suffix was dropped, so `1L << 40`
// shifted an `int`; and a leading 0 did not make a constant octal, so `010` was
// ten. Constants past LONG_MAX, character constants and most escapes did not
// lex at all. Found by probing the C surface against cc.

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int m1 = -argc;
    printf("%d\n", m1 < 0x80000000);
    printf("%d\n", m1 < 2147483648);
    printf("%d\n", m1 < 0x7fffffff);
    printf("%d\n", m1 < 0xffffffffffffffff);
    printf("%ld\n", 1L << 40);
    printf("%lu\n", 1UL << 63);
    printf("%ld\n", 1LL << 35);
    printf("%d %d %d\n", 010, 0777, 0);
    printf("%lu\n", 18446744073709551615u);
    printf("%lu\n", 0x8000000000000000 >> 60);
    printf("%d %d %d %d\n", 'A', '\n', '\0', '\\');
    printf("%d %d %d\n", '\'', '"', '\x41');
    printf("%d %d %d\n", '\xff', '\177', '\t');
    printf("%d %d\n", '\r', '\a');
    char s[4];
    s[0] = 'h';
    s[1] = 'i';
    s[2] = '\n';
    s[3] = 0;
    printf("%s", s);
    printf("a\x42\103\n");
    printf("%d\n", -2147483648 < 0);
    printf("%u\n", 4294967295u + 1u);
    printf("%lu\n", 4294967295 + 1);
    return 0;
}

// OUTPUT: 0
// OUTPUT: 1
// OUTPUT: 1
// OUTPUT: 0
// OUTPUT: 1099511627776
// OUTPUT: 9223372036854775808
// OUTPUT: 34359738368
// OUTPUT: 8 511 0
// OUTPUT: 18446744073709551615
// OUTPUT: 8
// OUTPUT: 65 10 0 92
// OUTPUT: 39 34 65
// OUTPUT: -1 127 9
// OUTPUT: 13 7
// OUTPUT: hi
// OUTPUT: aBC
// OUTPUT: 1
// OUTPUT: 0
// OUTPUT: 4294967296
// EXIT: 0
