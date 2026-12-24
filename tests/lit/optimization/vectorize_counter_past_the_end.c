// The last step takes the counter past the greatest signed value, so where it stops is
// not a constant of its type.
//
// OUTPUT: 16 16
//
// EXIT: 0

extern int printf(const char *f, ...);
int cell[2] = {3, 4};

__attribute__((noinline)) unsigned past(const int *p) {
    unsigned s = 0;
    for (unsigned i = 2147483637u; i < 2147483647u; i += 3u) s += (unsigned)*p + 1u;
    return s;
}

__attribute__((noinline)) unsigned up_to(const int *p) {
    unsigned s = 0;
    for (unsigned i = 2147483635u; i < 2147483647u; i += 3u) s += (unsigned)*p + 1u;
    return s;
}

int main(void) {
    printf("%u %u\n", past(cell), up_to(cell));
    return 0;
}
