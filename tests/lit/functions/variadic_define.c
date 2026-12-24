// Functions with `...`: arguments from registers and from the stack, structs among them, a
// list that is passed on, copied, and given to libc's vprintf.
// OUTPUT: 0 58 14757
// OUTPUT: 3 1.5 blitz: text 42 2.25 x 1099511627776 0.5 0.25
// OUTPUT: 4 2.5 many: 1 2 3 4 5 6 7 8 9 38
// OUTPUT: 6105 55105
// OUTPUT: p12 m34 f56 t789 b12 l77 
// OUTPUT: 341348 6
// OUTPUT: t789 p12 b12 p12 p12 f56 f56 f56 f56 m34 l77 
// OUTPUT: 223438784576 11
// OUTPUT: 7
//
// EXIT: 0
typedef __builtin_va_list va_list;
extern int printf(const char *format, ...);
extern int vprintf(const char *format, va_list args);

struct pair { long a, b; };
struct mixed { double x; int n; };
struct floats { double x, y; };
struct three { int a, b, c; };
struct big { long a, b, c; };

__attribute__((noinline)) long sum(int count, ...) {
    va_list args;
    __builtin_va_start(args, count);
    long total = 0;
    for (int i = 0; i < count; i++) total = total * 3 + __builtin_va_arg(args, int);
    __builtin_va_end(args);
    return total;
}

// Takes three integer registers and one SSE register by name.
__attribute__((noinline)) int say(int level, double scale, char *who, const char *format, ...) {
    va_list args;
    __builtin_va_start(args, format);
    printf("%d %g %s: ", level, scale, who);
    int written = vprintf(format, args);
    __builtin_va_end(args);
    return written;
}


static double next(va_list *args) { return __builtin_va_arg(*args, double); }

static double read_two(va_list args) {
    double first = __builtin_va_arg(args, double);
    return first * 100 + __builtin_va_arg(args, double);
}

__attribute__((noinline)) double twice(int count, ...) {
    va_list args, again;
    __builtin_va_start(args, count);
    __builtin_va_copy(again, args);
    double total = 0;
    for (int i = 0; i < count; i++) total += __builtin_va_arg(args, double);
    // The list that a function takes values from has moved on here.
    total = total * 1000 + read_two(again) + next(&again);
    __builtin_va_end(again);
    __builtin_va_end(args);
    return total;
}

__attribute__((noinline)) struct big structs(const char *kinds, ...) {
    va_list args;
    __builtin_va_start(args, kinds);
    struct big seen = {0, 0, 0};
    for (; *kinds; kinds++) {
        long value = 0;
        switch (*kinds) {
        case 'p': { struct pair p = __builtin_va_arg(args, struct pair); value = p.a * 10 + p.b; break; }
        case 'm': { struct mixed m = __builtin_va_arg(args, struct mixed); value = m.x * 10 + m.n; break; }
        case 'f': { struct floats f = __builtin_va_arg(args, struct floats); value = f.x * 10 + f.y; break; }
        case 't': { struct three t = __builtin_va_arg(args, struct three); value = t.a * 100 + t.b * 10 + t.c; break; }
        case 'b': value = __builtin_va_arg(args, struct big).c; break;
        case 'l': value = *__builtin_va_arg(args, long *); break;
        }
        printf("%c%ld ", *kinds, value);
        seen.a = seen.a * 7 + value;
        seen.b++;
    }
    printf("\n");
    return seen;
}

// Never reads what it is passed.
static int ignores(int first, ...) { return first + 1; }

int main() {
    printf("%ld %ld %ld\n", sum(0), sum(4, 1, 2, 3, 4), sum(9, 1, 2, 3, 4, 5, 6, 7, 8, 9));
    int written = say(3, 1.5, "blitz", "%s %d %.2f %c %ld %g %g\n", "text", 42, 2.25, 'x', 1l << 40, 0.5, 0.25);
    say(4, 2.5, "many", "%g %g %g %g %g %g %g %g %g %d\n", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, written);
    printf("%g %g\n", twice(3, 1.0, 2.0, 3.0), twice(10, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0));
    struct pair p = {1, 2};
    struct mixed m = {3, 4};
    struct floats f = {5, 6};
    struct three t = {7, 8, 9};
    struct big b = {10, 11, 12};
    long far = 77;
    struct big seen = structs("pmftbl", p, m, f, t, b, &far);
    printf("%ld %ld\n", seen.a, seen.b);
    seen = structs("tpbppffffml", t, p, b, p, p, f, f, f, f, m, &far);
    printf("%ld %ld\n", seen.a, seen.b);
    printf("%d\n", ignores(1, 2.0, p, b) + ignores(4));
    return 0;
}
