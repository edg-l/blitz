// Loops whose limit is the last value of its type, or the last signed one read as unsigned.
// OUTPUT: 0 6 0

extern int printf(char* fmt, ...);

long a[8];

__attribute__((noinline)) long down(long* p) {
    long s = 0;
    for (unsigned long i = 9223372036854775805ul; i > 9223372036854775807ul; i = i - 1) {
        p[i] = p[i] + 3;
        s = s + p[i];
    }
    return s;
}

__attribute__((noinline)) long up(long* p) {
    long s = 0;
    for (long i = 0; i <= 9223372036854775807; i = i + 1) {
        if (i == 6) {
            return i;
        }
        s = s + p[i];
    }
    return s;
}

__attribute__((noinline)) long inclusive(long* p) {
    long s = 0;
    for (unsigned long i = 18446744073709551615ul; i <= 9223372036854775807ul; i = i + 1) {
        s = s + p[i];
    }
    return s;
}

int main() {
    printf("%ld %ld %ld\n", down(a), up(a), inclusive(a));
    return 0;
}
