// A flag set and cleared inside a loop that also calls out and leaves early.
// Each copy makes its own call and load, and the loop's two ways out carry
// different values.

// OUTPUT: 3 5 1
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline))
int is_space(int c) {
    return c == 32;
}

__attribute__((noinline))
int words(char* s, int limit) {
    int in_word = 0;
    int count = 0;
    int i = 0;
    while (s[i] != 0) {
        if (is_space((int)s[i])) {
            in_word = 0;
        } else {
            if (in_word == 0) {
                count = count + 1;
                if (count == limit) { break; }
            }
            in_word = 1;
        }
        i = i + 1;
    }
    return count;
}

int main(int argc, char** argv) {
    printf("%d %d %d\n", words("one two  three four", 3), words(" a b c d e ", 99), words("x", 9));
    return 0;
}
