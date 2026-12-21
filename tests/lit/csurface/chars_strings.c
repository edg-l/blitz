// Character constants, string literals and escapes.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
extern int puts(char* s);
int len(char* s) { int n = 0; while (s[n]) { n++; } return n; }
int main() {
    char* s = "hello\tworld\n";
    printf("%d\n", len(s));
    printf("%s", s);
    char buf[16];
    for (int i = 0; i < 5; i++) { buf[i] = 'a' + i; }
    buf[5] = 0;
    puts(buf);
    printf("%d %d\n", 'A', '\n');
    printf("%d\n", "abc"[1]);
    char c = 'z';
    printf("%c\n", c - 25);
    printf("%d\n", '\\');
    printf("%d\n", '\0');
    char hi = 0x80;
    printf("%d\n", hi);
    printf("%x\n", 255);
    printf("%%\n");
    return 0;
}

// OUTPUT: 12
// OUTPUT: hello	world
// OUTPUT: abcde
// OUTPUT: 65 10
// OUTPUT: 98
// OUTPUT: a
// OUTPUT: 92
// OUTPUT: 0
// OUTPUT: -128
// OUTPUT: ff
// OUTPUT: %
// EXIT: 0
