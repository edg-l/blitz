// A function entered by an interrupt gives back every register and leaves with `iretq`. Its
// first parameter is the address of what the processor pushed, and its second the error code,
// which it takes off the stack. A program can enter one as the processor would.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # count
// CHECK: cld
// CHECK: iretq
//
// CHECK-LABEL: # skip
// CHECK: cld
// CHECK-NEXT: sub    rsp,0x8
// CHECK: pop    rax
// CHECK-NEXT: add    rsp,0x10
// CHECK-NEXT: iretq
//
// OUTPUT: 0 registers changed, 1 interrupts, sum 28.0
// OUTPUT: 0 registers changed, 2 interrupts, sum 56.0
// OUTPUT: error 77, resumed 3 bytes on
//
// EXIT: 0

extern int printf(char* fmt, ...);

long before[24];
long after[24];
int interrupts;
long error;
double sum;
int misaligned;

// Counts the calls that did not have RSP a multiple of 16.
__attribute__((naked)) void check_alignment(void) {
    asm("leaq 8(%rsp), %rax; andl $15, %eax; addl %eax, misaligned; ret");
}

// Uses SSE registers, and any the convention of calls lets it change.
__attribute__((noinline)) void work(double* values, int n) {
    check_alignment();
    for (int i = 0; i < n; i++) {
        sum = sum + values[i];
    }
}

double values[8];

__attribute__((interrupt)) void count(long* pushed) {
    interrupts = interrupts + 1;
    check_alignment();
    work(&values[0], 8);
}

__attribute__((interrupt)) void skip(long* pushed, unsigned long code) {
    error = (long)code;
    pushed[0] = pushed[0] + 3;
    check_alignment();
    interrupts = interrupts + 1;
}

// Fills every register, enters `count` as an interrupt would and stores what they hold after.
__attribute__((naked)) void interrupt_with_full_registers(void) {
    asm("pushq %rbx; pushq %rbp; pushq %r12; pushq %r13; pushq %r14; pushq %r15\n"
        "movq $101, %rax; movq $102, %rbx; movq $103, %rcx; movq $104, %rdx\n"
        "movq $105, %rsi; movq $106, %rdi; movq $107, %rbp; movq $108, %r8\n"
        "movq $109, %r9; movq $110, %r10; movq $111, %r11; movq $112, %r12\n"
        "movq $113, %r13; movq $114, %r14; movq $115, %r15\n"
        "movq %rax, %xmm0; movq %rbx, %xmm1; movq %rcx, %xmm7; movq %rdx, %xmm15\n"
        "movlhps %xmm0, %xmm15\n"
        "movq %rax, before; movq %rbx, before+8; movq %rcx, before+16; movq %rdx, before+24\n"
        "movq %rsi, before+32; movq %rdi, before+40; movq %rbp, before+48; movq %r8, before+56\n"
        "movq %r9, before+64; movq %r10, before+72; movq %r11, before+80; movq %r12, before+88\n"
        "movq %r13, before+96; movq %r14, before+104; movq %r15, before+112\n"
        "movq %rsp, before+120\n"
        "movups %xmm0, before+128; movups %xmm1, before+144\n"
        "movups %xmm7, before+160; movups %xmm15, before+176\n"
        "std\n"
        // What the processor pushes, from a multiple of 16 down.
        "movq %rsp, after\n"
        "andq $-16, %rsp\n"
        "pushq $0; movw %ss, (%rsp)\n"
        "pushq after\n"
        "pushfq\n"
        "pushq $0; movw %cs, (%rsp)\n"
        "pushq $1f\n"
        "jmp count\n"
        "1:\n"
        // The direction flag is as it was.
        "pushfq; btq $10, (%rsp); jc 2f\n"
        "movq $0, %rax\n"
        "2: leaq 8(%rsp), %rsp\n"
        "cld\n"
        "movq %rax, after; movq %rbx, after+8; movq %rcx, after+16; movq %rdx, after+24\n"
        "movq %rsi, after+32; movq %rdi, after+40; movq %rbp, after+48; movq %r8, after+56\n"
        "movq %r9, after+64; movq %r10, after+72; movq %r11, after+80; movq %r12, after+88\n"
        "movq %r13, after+96; movq %r14, after+104; movq %r15, after+112\n"
        "movq %rsp, after+120\n"
        "movups %xmm0, after+128; movups %xmm1, after+144\n"
        "movups %xmm7, after+160; movups %xmm15, after+176\n"
        "popq %r15; popq %r14; popq %r13; popq %r12; popq %rbp; popq %rbx\n"
        "ret");
}

// Enters `skip` with an error code. It goes back to behind the three bytes of `xorq`.
__attribute__((naked)) long interrupt_with_error(void) {
    asm("movq %rsp, %rcx\n"
        "movl $3, %eax\n"
        "andq $-16, %rsp\n"
        "pushq $0; movw %ss, (%rsp)\n"
        "pushq %rcx\n"
        "pushfq\n"
        "pushq $0; movw %cs, (%rsp)\n"
        "pushq $1f\n"
        "pushq $77\n"
        "jmp skip\n"
        "1: xorq %rax, %rax\n"
        "ret");
}

int main() {
    for (int i = 0; i < 8; i++) {
        values[i] = (double)i;
    }
    for (int round = 0; round < 2; round++) {
        interrupt_with_full_registers();
        int changed = 0;
        for (int i = 0; i < 24; i++) {
            changed += before[i] != after[i];
        }
        printf("%d registers changed, %d interrupts, sum %.1f\n", changed, interrupts, sum);
    }
    long on = interrupt_with_error();
    printf("error %ld, resumed %ld bytes on\n", error, on);
    long handler = (long)skip;
    return handler != (long)&skip || interrupts != 3 || misaligned != 0;
}
