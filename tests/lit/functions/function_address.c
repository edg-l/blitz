// A function's name is its address where it is not called, with `&` or without. One that is
// used in no other way stays in the program, and it can be one from a library.
//
// OUTPUT: 1 1 1
// OUTPUT: 42
//
// EXIT: 0

extern int printf(char* fmt, ...);
extern int puts(char* s);
extern int atexit(void* f);

int plain(int x) {
    return x + 1;
}

void at_the_end(void) {
    printf("42\n");
}

int main() {
    long a = (long)plain;
    long b = (long)&plain;
    printf("%d %d %d\n", a != 0, a == b, (long)puts != a);
    return atexit(at_the_end);
}
