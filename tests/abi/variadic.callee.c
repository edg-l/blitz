// Reads what an `ms_abi` caller passes through `...`. For cc only: tinyc defines variadic
// functions for the System V convention.
#include <stdarg.h>

__attribute__((ms_abi)) int callee(int count, ...) {
    __builtin_ms_va_list args;
    __builtin_ms_va_start(args, count);
    int wrong = 0;
    for (int i = 0; i < count; i = i + 1) {
        if (i % 2 == 0) {
            wrong += __builtin_va_arg(args, double) != i + 0.5;
        } else {
            wrong += __builtin_va_arg(args, int) != i;
        }
    }
    __builtin_ms_va_end(args);
    return wrong;
}
