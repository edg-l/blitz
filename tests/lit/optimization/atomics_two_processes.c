// Two processes on one shared page. A counter raised with `lock xadd`, a second one
// raised by a compare-exchange loop and a third under a spin lock lose updates if any
// of the three is not atomic. The third is a plain counter, so it also loses them if
// an access moves out from between taking the lock and releasing it.

// OUTPUT: 400000 400000 400000
// EXIT: 0

extern int printf(char* fmt, ...);
extern int* mmap(int* addr, long len, int prot, int flags, int fd, long off);
extern int fork();
extern int waitpid(int pid, int* status, int options);
extern void _exit(int status);

__attribute__((noinline)) void work(int* shared, int rounds) {
    for (int i = 0; i < rounds; i = i + 1) {
        __atomic_fetch_add(shared + 0, 1, 5);
        int seen = __atomic_load_n(shared + 1, 5);
        while (!__atomic_compare_exchange_n(shared + 1, &seen, seen + 1, 0, 5, 5)) {
        }
        while (__atomic_exchange_n(shared + 2, 1, 5)) {
        }
        shared[3] = shared[3] + 1;
        __atomic_store_n(shared + 2, 0, 5);
    }
}

int main() {
    // PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS.
    int* shared = mmap(0, 4096, 3, 33, -1, 0);
    int child = fork();
    work(shared, 200000);
    if (child == 0) {
        _exit(0);
    }
    waitpid(child, 0, 0);
    printf("%d %d %d\n", shared[0], shared[1], shared[3]);
    return 0;
}
