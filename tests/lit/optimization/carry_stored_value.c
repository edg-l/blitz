// A load of what the previous iteration stored takes the stored value from a
// register: `a[i] = a[i] + a[i - 1]` keeps `a[i - 1]` from the iteration that
// wrote it instead of reading it back through memory.
//
// Five loops. The first two are carried: a running sum counting up, and one
// counting down that reads `b[i + 1]`. The third stores only on some
// iterations, so the location can hold an older value and the load stays. The
// fourth has a second store to the same array that can overwrite the location
// between the two, so the load stays. The fifth runs zero times at one argc
// and twice at another, and its first-iteration load, moved before the loop,
// still reads inside the array.

// OUTPUT: 1830
// OUTPUT: 2400
// OUTPUT: 714
// OUTPUT: 467
// OUTPUT: 41
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int a[64];
    int b[64];
    int n = 60 + argc;
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = i;
        b[i] = (i * 3) & 31;
    }

    for (int i = 1; i < n; i = i + 1) {
        a[i] = (a[i] + a[i - 1]) & 4095;
    }
    printf("%d\n", a[n - 1]);

    for (int i = 62; i >= 0; i = i - 1) {
        b[i] = (b[i] + b[i + 1] + argc) & 1023;
    }
    int s1 = 0;
    for (int i = 0; i < 64; i = i + 1) {
        s1 = s1 + b[i];
    }
    printf("%d\n", s1 & 4095);

    for (int i = 1; i < n; i = i + 1) {
        if ((i & 3) == argc) {
            a[i] = a[i - 1] + 1;
        }
    }
    int s2 = 0;
    for (int i = 0; i < 64; i = i + 1) {
        s2 = s2 + (a[i] & 15);
    }
    printf("%d\n", s2 + 200);

    for (int i = 1; i < n; i = i + 1) {
        b[i] = b[i - 1] + 2;
        b[(i * 7) & 63] = i;
    }
    int s3 = 0;
    for (int i = 0; i < 64; i = i + 1) {
        s3 = s3 + (b[i] & 15);
    }
    printf("%d\n", s3);

    int last = 40;
    for (int i = 3; i < argc + 2; i = i + 1) {
        a[i] = a[i - 1] + 1;
        last = a[i];
    }
    printf("%d\n", last + 1);
    return 0;
}
