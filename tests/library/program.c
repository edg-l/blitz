// The program that uses library.c.

int printf(const char *, ...);
int from_main = 3;
extern int shared;
extern __thread int tls;
int overridden(void) { return 2; }
int run(int);
int *tls_address(void);
__attribute__((constructor(200))) void second(void) { printf("second\n"); }
__attribute__((constructor(150))) void first(void) { printf("first\n"); }
int main(void) { shared = 6; int r = run(4); printf("%d %d %d\n", r, tls, tls_address() == &tls); return 0; }
