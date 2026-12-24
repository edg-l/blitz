// Two processes on one shared page. A counter raised with `lock xadd`, a second one
// raised by a compare-exchange loop and a third under a spin lock lose updates if any
// of the three is not atomic. The third is a plain counter, so it also loses them if
// an access moves out from between taking the lock and releasing it, which it does with a
// store in release order.
//
// Then each process flips bits of its own in one word, and counts how often its own bits
// were not as it left them. They wait for each other first: on a busy machine one could be
// done before the other starts.

// OUTPUT: 400000 400000 400000
// OUTPUT: 0 lost, 0 left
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
        __atomic_store_n(shared + 2, 0, __ATOMIC_RELEASE);
    }
}

__attribute__((noinline)) void flip(int* word, int* lost, int mine, int rounds) {
    int held = 0;
    for (int i = 0; i < rounds; i = i + 1) {
        int was = __atomic_fetch_xor(word, mine, 5);
        if ((was & mine) != held) {
            __atomic_fetch_add(lost, 1, 5);
        }
        was = __atomic_fetch_and(word, ~mine, 5);
        if ((was & mine) != (held ^ mine)) {
            __atomic_fetch_add(lost, 1, 5);
        }
        __atomic_fetch_or(word, mine, 5);
        held = mine;
    }
    __atomic_fetch_and(word, ~mine, 5);
}

__attribute__((noinline)) void meet(int* arrived) {
    __atomic_fetch_add(arrived, 1, 5);
    while (__atomic_load_n(arrived, 5) < 2) {
        __builtin_ia32_pause();
    }
}

int main() {
    // PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS.
    int* shared = mmap(0, 4096, 3, 33, -1, 0);
    int child = fork();
    work(shared, 200000);
    meet(shared + 48);
    flip(shared + 16, shared + 32, child == 0 ? 0x5555 : 0xAAAA, 300000);
    if (child == 0) {
        _exit(0);
    }
    waitpid(child, 0, 0);
    printf("%d %d %d\n", shared[0], shared[1], shared[3]);
    printf("%d lost, %d left\n", shared[32], shared[16]);
    return 0;
}
