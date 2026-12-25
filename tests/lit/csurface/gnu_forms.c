// Forms of C11 and gcc that real programs use: alignment of members and variables, ranges,
// literals outside of functions, repeated declarations, and attributes that change nothing.
int printf(const char *format, ...);

struct Member { char c; __attribute__((aligned(16))) int x; char d; };
struct Behind { char c; int x __attribute__((aligned(16))); char d; };
struct Whole { char c; int x; } __attribute__((aligned(32)));
struct __attribute__((aligned(32))) Before { char c; int x; };
struct Packed { _Alignas(8) char a; _Alignas(long) short b; char c; } __attribute__((packed));
struct Open { int length; union { char bytes[0]; short words[0]; } data; };
_Static_assert(sizeof(struct Member) == 32, "a member's alignment counts");
_Alignas(64) char buffer[3];
struct Whole whole;

static int counted;
static int *where = &counted;
static int counted = 5;
static int counted;

static int *lists[] = {[1] = (int[]){1, 2, 3}, [0] = (int[]){9}};
static const int ranges[12] = {[2 ... 5] = 7, [8] = 1, 2, [10 ... 11] = 4};

static __attribute__((const, warn_unused_result)) int kind(int c) {
    switch (c) {
    case '0' ... '9': return 1;
    case 'a' ... 'f':
        c++;
        __attribute__((fallthrough));
    case 'z': return c;
    default: return 0;
    }
}

static int total(const int values[static 3]) { return values[0] + values[1] + values[2]; }
static int (__attribute__((noinline)) *chosen)(int) = kind;
static void use(char *p) { *p = 1; }

int main(void) {
    char a;
    __attribute__((aligned(16))) char b[5];
    _Alignas(16) char c;
    use(&a), use(b), use(&c);
    printf("%d %d %d %d\n", (int)((long)b & 15), (int)((long)&c & 15), (int)((long)buffer & 63), (int)((long)&whole & 31));
    printf("%d %d %d %d %d %d\n", (int)sizeof(struct Member), (int)sizeof(struct Behind), (int)sizeof(struct Whole),
           (int)sizeof(struct Before), (int)sizeof(struct Packed), (int)sizeof(struct Open));
    printf("%d %d %d %d\n", *where, lists[0][0], total(lists[1]), (int)_Alignof(struct Whole));
    for (int i = 0; i < 12; i++) printf("%d ", ranges[i]);
    printf("%d %d %d %d\n", kind('5'), chosen('c'), kind('z'), kind('G'));
    printf("%d %.4f %g %d\n", 0b1011, 0x1.8p1, 0x1p-1074, __builtin_constant_p(3) + __builtin_constant_p(a));
    return 0;
}
// OUTPUT: 0 0 0 0
// OUTPUT: 32 32 32 32 16 4
// OUTPUT: 5 9 6 32
// OUTPUT: 0 0 7 7 7 7 0 0 1 2 4 4 1 100 122 0
// OUTPUT: 11 3.0000 4.94066e-324 1
