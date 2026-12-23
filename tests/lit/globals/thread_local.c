// Every thread has its own copy of a thread-local variable, which starts out as the
// initial value whatever the other threads did.
//
// OUTPUT: main 5 7 0 9
// OUTPUT: worker saw 5 1 0 2, shared 1
// OUTPUT: worker left 105 201 303 2
// OUTPUT: main 6 7 40 9, shared 2
// OUTPUT: apart 1 1
// EXIT: 0

extern int printf(char* fmt, ...);
extern int pthread_create(long* thread, void* attr, void* start, void* arg);
extern int pthread_join(long thread, void* result);

_Thread_local int set = 5;
__thread long big = 1;
_Thread_local int cleared[100];
_Thread_local char byte __attribute__((aligned(64))) = 2;
int shared;
long addresses[4];

__attribute__((noinline)) int add_up(int n) {
    for (int i = 0; i < n; i++) {
        cleared[i] = cleared[i] + i;
        set = set + 1;
    }
    return cleared[n - 1];
}

// Started by `start_worker` only, so it has a section of its own to be kept.
__attribute__((section("threads"))) void* worker(void* arg) {
    printf("worker saw %d %d %d %d, shared %d\n", set, (int)big, cleared[40], byte, shared);
    int* own = &set;
    *own = *own + 100;
    big = big + 200;
    cleared[40] = 303;
    shared = shared + 1;
    addresses[1] = (long)own;
    addresses[2] = (long)&byte & 63;
    printf("worker left %d %d %d %d\n", set, (int)big, cleared[40], byte);
    return arg;
}

void* worker_address(void) {
    void* address;
    asm("leaq worker(%%rip), %0" : "=r"(address));
    return address;
}

int main(void) {
    big = 7;
    byte = 9;
    printf("main %d %d %d %d\n", set, (int)big, cleared[40], byte);
    shared = 1;
    long thread;
    pthread_create(&thread, (void*)0, worker_address(), (void*)0);
    pthread_join(thread, (void*)0);
    set = set + 1;
    cleared[40] = cleared[40] + 40;
    addresses[0] = (long)&set;
    printf("main %d %d %d %d, shared %d\n", set, (int)big, cleared[40], byte, shared);
    printf("apart %d %d\n", addresses[0] != addresses[1], addresses[2] == 0);
    return add_up(3) - 2;
}
