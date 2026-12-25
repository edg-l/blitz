// A shared library: it has variables that the program replaces or reads, one per thread, a
// function that the program has a stronger one of, and a table of addresses.
//
// Built and compared with cc by tests/run_library.sh.

int printf(const char *, ...);
extern int from_main;
int shared = 5;
static int hidden_count = 1;
__attribute__((visibility("hidden"))) int hid = 9;
__thread int tls = 7;
static __thread int stls = 3;
__attribute__((weak)) int maybe(int);
__attribute__((weak)) int overridden(void) { return 1; }
static const char *names[] = {"zero", "one", "two"};
int callback(int x) { return x + shared; }
int (*table[2])(int) = {callback, 0};
__attribute__((constructor)) static void start(void) { hidden_count += 10; }
__attribute__((destructor)) static void stop(void) { printf("stop %d\n", hidden_count); }
int pick(int k) {
    switch (k) {
    case 0: return 11; case 1: return 22; case 2: return shared; case 3: return 44; case 4: return 5;
    case 5: return 66; case 6: return 7 * from_main; case 7: return 88; case 8: return 90; case 9: return 1;
    }
    return -1;
}
int run(int x) {
    tls += x; stls += tls; hid++;
    int s = 0;
    for (int i = 0; i < 11; i++) s += pick(i);
    if (maybe) s += maybe(1000);
    printf("%s %d %d %d %d\n", names[x % 3], s, hidden_count, stls, overridden());
    return table[0](x) + hid + (&callback == table[0]);
}
int *tls_address(void) { return &tls; }
