// Functions that are one processor instruction.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # send
// CHECK-NOT: call
// CHECK: out    dx,al
// CHECK: out    dx,ax
// CHECK: out    dx,eax
//
// CHECK-LABEL: # receive
// CHECK: in     al,dx
// CHECK: in     ax,dx
// CHECK: in     eax,dx
//
// CHECK-LABEL: # wait
// CHECK: lidt
// CHECK: sti
// CHECK: hlt
// CHECK: cli
//
// CHECK-LABEL: # spin
// CHECK: pause
//
// OUTPUT: the counter goes up
//
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) void send(int port, int value) {
    __outbyte(port, value);
    __outword(port, value);
    __outdword(port, value);
}

__attribute__((noinline)) unsigned int receive(int port) {
    unsigned int sum = __inbyte(port);
    sum += __inword(port);
    return sum + __indword(port);
}

__attribute__((noinline)) void wait(short* table) {
    __lidt(table);
    _enable();
    __halt();
    _disable();
}

__attribute__((noinline)) void spin(int rounds) {
    for (int i = 0; i < rounds; i++) {
        __builtin_ia32_pause();
    }
}

int main(int argc, char** argv) {
    // Only a kernel can run these.
    if (argc > 100) {
        send(argc, argc);
        short table[8];
        table[0] = (short)receive(argc);
        wait(&table[0]);
    }
    unsigned long start = __builtin_ia32_rdtsc();
    spin(100);
    if (__builtin_ia32_rdtsc() > start) {
        printf("the counter goes up\n");
    }
    return 0;
}
