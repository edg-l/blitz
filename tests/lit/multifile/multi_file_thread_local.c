// A thread-local variable that another file defines.
// EXTRA_FILE: helper_thread_local.c
// OUTPUT: 41 42 43 1

extern _Thread_local int own;
extern __thread long table[4];
extern int bump(void);
extern int printf(char* fmt, ...);

int main() {
    int first = own;
    own = own + 1;
    int second = own;
    int third = bump();
    printf("%d %d %d %d\n", first, second, third, (int)table[3]);
    return 0;
}
