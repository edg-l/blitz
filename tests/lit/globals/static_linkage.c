// What is `static` is this file's alone: libc's own `index` and `signgam` stay as they are, one
// declaration that says so is enough, and a function that is inlined everywhere is gone.
// CHECK-NOT: # thrice
// CHECK-LABEL: # kept
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// OUTPUT: 52 107 5 2
//
// EXIT: 0
extern int printf(const char *f, ...);

static int signgam = 5;
static long index(long x);
static int twice(int x) { return x * 2; }
static int thrice(int x) { return x * 3; }
static _Thread_local int each = 3;

__attribute__((noinline)) long kept(long x) { return index(x) + thrice(signgam); }

long index(long x) { return x - each; }

static int called(int x) { return x + 100; }
static int (*table[2])(int) = {twice, called};

int count(void) {
    static int signgam;
    return ++signgam;
}

int main(int argc, char **argv) {
    count();
    printf("%ld %d %d %d\n", kept(40), table[argc & 1](7), signgam, count());
    return 0;
}
