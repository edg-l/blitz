// A naked function is its assembly and nothing else: no frame, no return of its own. Its
// text can jump inside itself, call a function that no C code calls and use a global.
//
// OUTPUT: 42 7 120
// OUTPUT: 91
// OUTPUT: 1000 1042

extern int printf(char* fmt, ...);

int total = 1000;

__attribute__((naked)) int add(int a, int b) {
    asm("leal (%rdi,%rsi), %eax");
    asm("ret");
}

__attribute__((naked)) long factorial(long n) {
    asm("movl $1, %eax\n"
        "1: testq %rdi, %rdi\n"
        "jle 2f\n"
        "imulq %rdi, %rax\n"
        "decq %rdi\n"
        "jmp 1b\n"
        "2: ret");
}

__attribute__((noinline)) int only_from_assembly(int x) {
    return x * 13;
}

__attribute__((naked)) int through(int x) {
    asm("subq $8, %rsp; call only_from_assembly; addq $8, %rsp; ret");
}

__attribute__((naked)) int bump(int by) {
    asm("movl total(%rip), %eax; addl %edi, total(%rip); ret");
}

int main() {
    printf("%d %d %d\n", add(40, 2), add(-3, 10), (int)factorial(5));
    printf("%d\n", through(7));
    int before = bump(42);
    printf("%d %d\n", before, total);
    return 0;
}
