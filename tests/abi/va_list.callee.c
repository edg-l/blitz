// Takes two rounds of arguments from a list that its caller, or its caller's, started.
struct mixed { double x; int n; };
struct big { long a, b, c; };

int callee(int rounds, __builtin_va_list list) {
    int wrong = 0;
    for (int i = 0; i < rounds; i = i + 1) {
        wrong += __builtin_va_arg(list, int) != 10 * i + 1;
        wrong += __builtin_va_arg(list, double) != 10 * i + 2.5;
        struct mixed m = __builtin_va_arg(list, struct mixed);
        wrong += m.x != 10 * i + 3 || m.n != 10 * i + 4;
        struct big b = __builtin_va_arg(list, struct big);
        wrong += b.a != 10 * i + 5 || b.b != 10 * i + 6 || b.c != 10 * i + 7;
    }
    return wrong;
}
