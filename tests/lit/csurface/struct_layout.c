// sizeof and member offsets with padding (System V layout).
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
struct S { char a; int b; char c; };
struct T { char a; char b; short c; long d; };
struct U { char a[3]; };
struct V { double d; char c; };
int main() {
    printf("%ld %ld %ld %ld\n", sizeof(char), sizeof(short), sizeof(int), sizeof(long));
    printf("%ld %ld %ld\n", sizeof(float), sizeof(double), sizeof(int*));
    printf("%ld %ld %ld %ld\n", sizeof(struct S), sizeof(struct T), sizeof(struct U), sizeof(struct V));
    struct S s;
    s.a = 1; s.b = 2; s.c = 3;
    char* base = (char*)&s;
    char* pb = (char*)&s.b;
    printf("%ld\n", pb - base);
    struct S arr[2];
    char* e1 = (char*)&arr[1];
    printf("%ld\n", e1 - (char*)arr);
    return 0;
}

// OUTPUT: 1 2 4 8
// OUTPUT: 4 8 8
// OUTPUT: 12 16 3 16
// OUTPUT: 4
// OUTPUT: 12
// EXIT: 0
