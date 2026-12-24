// `+x` is x with the integer promotions.
// OUTPUT: 4 4 12
// OUTPUT: 98 1.25 -0.5 6 98
//
// EXIT: 0
extern int printf(const char *f, ...);
int table[+3] = {+1, +2, 3};
double third = +0.5;

int main(int argc, char **argv) {
    char c = argc + 'a';
    float f = argc;
    printf("%lu %lu %lu\n", sizeof(+c), sizeof(+f), sizeof table);
    printf("%d %g %g %d %d\n", +c, +f + 0.25, +third - +f, 5 - +-argc, + +c);
    return 0;
}
