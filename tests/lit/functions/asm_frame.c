// Assembly in a function may push, so what the function keeps in memory is above RSP even
// where nothing is called and the red zone would do, and a debugger finds it by RBP.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # pushes
// CHECK: mov    rbp,rsp
// CHECK: sub    rsp,
// CHECK: push   0x0
// CHECK: pop    rax
// CHECK: ret
//
// Assembly that leaves the stack alone needs no frame, and its operands go straight to the
// registers it reads.
//
// CHECK-LABEL: # out
// CHECK-NOT: rsp
// CHECK: out    dx,al
// CHECK-NEXT: ret
//
// OUTPUT: 7

extern int printf(char* fmt, ...);

__attribute__((noinline)) int pushes(int x) {
    volatile int kept[8];
    kept[0] = x;
    asm("pushq $0; popq %%rax" : : : "rax");
    return kept[0];
}

__attribute__((noinline)) void out(int value, int port) {
    asm volatile("outb %b0, %w1" : : "a"(value), "Nd"(port));
}

int main() {
    printf("%d\n", pushes(7));
    if (pushes(1) == 2) {
        out(1, 2);
    }
    return 0;
}
