// Functions and `extern` variables declared in functions.
// OUTPUT: 39 78 42
//
// EXIT: 0
int main() {
    extern int printf(const char *format, ...);
    extern int counter, table[];
    int twice(int);
    long far(int, long), (*through)(int, long) = far;
    counter++;
    for (int i = 0; i < 2; i++) {
        extern int counter;
        int bump(void);
        counter += bump() + table[i];
    }
    printf("%d %d %ld\n", counter, twice(counter), through(2, 40));
    return 0;
}

int counter = 5;
int table[3] = {10, 20, 30};

int bump(void) {
    static int calls;
    return ++calls;
}

int twice(int n) { return n * 2; }
long far(int a, long b) { return a + b; }
