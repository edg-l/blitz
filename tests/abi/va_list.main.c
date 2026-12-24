// OUTPUT: 0 0 7 8
// A `va_list` that one compiler starts and the other takes arguments from, which has moved
// on for the first when the second is done.
extern int printf(char* fmt, ...);
struct mixed { double x; int n; };
struct big { long a, b, c; };
extern int callee(int rounds, __builtin_va_list list);

__attribute__((noinline)) int start(int rounds, ...) {
    __builtin_va_list list, copy;
    __builtin_va_start(list, rounds);
    __builtin_va_copy(copy, list);
    int wrong = callee(rounds, list);
    int after = __builtin_va_arg(list, int);
    __builtin_va_end(list);
    wrong += 100 * callee(rounds, copy);
    after += __builtin_va_arg(copy, int);
    __builtin_va_end(copy);
    return after % 2 == 0 ? wrong + after / 2 - 7 * (rounds == 1) - 8 * (rounds == 4) : -1;
}

struct mixed mixed(int i) { struct mixed m = {10 * i + 3, 10 * i + 4}; return m; }
struct big big(int i) { struct big b = {10 * i + 5, 10 * i + 6, 10 * i + 7}; return b; }

int main() {
    int few = start(1, 1, 2.5, mixed(0), big(0), 7);
    int many = start(4, 1, 2.5, mixed(0), big(0), 11, 12.5, mixed(1), big(1), 21, 22.5, mixed(2), big(2),
                     31, 32.5, mixed(3), big(3), 8);
    printf("%d %d %d %d\n", few, many, 7, 8);
    return 0;
}
