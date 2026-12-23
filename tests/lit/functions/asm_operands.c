// An asm statement reads and writes C values where its constraints say, and the rest of the
// function keeps clear of every register it names.
//
// OUTPUT: 42 8 42
// OUTPUT: 22236d88fe5618cf 121fa00ad77d74
// OUTPUT: 15 0 7
// OUTPUT: 6917699 -44
// OUTPUT: 471
// OUTPUT: 3.0 561
// OUTPUT: 28 8765 20
// OUTPUT: 311403

extern int printf(char* fmt, ...);

int counter = 5;

int add(int a, int b) {
    int sum;
    asm("addl %2, %0" : "=r"(sum) : "0"(a), "r"(b));
    return sum;
}

long wide_multiply(unsigned long a, unsigned long b, unsigned long* high) {
    unsigned long low;
    asm("mulq %3" : "=a"(low), "=d"(*high) : "a"(a), "r"(b) : "cc");
    return low;
}

int named(int x) {
    __asm__ __volatile__("leal 3(%q[in],%q[in],2), %[out]" : [out] "=&r"(x) : [in] "r"(x));
    return x;
}

int in_memory(int x) {
    int y = 7;
    asm("addl %1, %0; incl counter(%%rip)" : "+m"(y) : "r"(x) : "memory");
    return y;
}

int widths(int x) {
    unsigned char low;
    unsigned short word;
    asm("movb %b2, %0; movw %w2, %1; xchgb %b1, %h1" : "=q"(low), "=a"(word) : "r"(x));
    return low * 100000 + word;
}

int constants(int x) {
    asm("addl %1, %0; imull %2, %0, %0; addl $%c3, %0" : "+r"(x) : "i"(10), "g"(-3), "n"(4));
    return x;
}

// Nothing can stay in a register across this.
int everything_taken(int a, int b, int c, int d, int e, int f) {
    int g = a * b;
    int h = c * d;
    int i = e * f;
    asm("xorl %%eax, %%eax; movl %%eax, %%ebx; movl %%eax, %%ecx; movl %%eax, %%edx;"
        "movl %%eax, %%esi; movl %%eax, %%edi; movl %%eax, %%r8d; movl %%eax, %%r9d;"
        "movl %%eax, %%r10d; movl %%eax, %%r11d; movl %%eax, %%r12d; movl %%eax, %%r13d;"
        "movl %%eax, %%r14d; movl %%eax, %%r15d" : : :
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
        "r14", "r15", "cc");
    return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h + 9 * i;
}

double floats_kept(double x, double y) {
    asm("pxor %%xmm0, %%xmm0; pxor %%xmm1, %%xmm1; pxor %%xmm2, %%xmm2" : : :
        "xmm0", "xmm1", "xmm2");
    return x * 2.0 + y;
}

// The operands start in each other's registers.
int rotated(int a, int b, int c) {
    int out;
    asm("shll $4, %%edi; addl %%esi, %%edi; shll $4, %%edi; leal (%%rdi,%%rdx), %%eax"
        : "=a"(out) : "D"(b), "S"(c), "d"(a) : "cc");
    return out;
}

__attribute__((noinline)) int called_from_asm(int x) {
    double half = x / 2.0;
    return (int)(half * 4.0) + 1;
}

// It steps over the red zone, which gcc uses here and blitz does not.
int calls(int x) {
    int out;
    asm("subq $128, %%rsp; call called_from_asm; addq $128, %%rsp" : "=a"(out) : "D"(x) :
        "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "memory", "cc",
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7");
    return out + x;
}

int four_outputs(int x) {
    int a;
    int b;
    int c;
    int d;
    asm("movl %4, %0; leal 1(%q4), %1; leal 2(%q4), %2; leal 3(%q4), %3"
        : "=&a"(a), "=&b"(b), "=&r"(c), "=&r"(d) : "r"(x));
    return a + 10 * b + 100 * c + 1000 * d;
}

int loop(int n) {
    int total = 0;
    int i;
    for (i = 0; i < n; i++) {
        int bit;
        asm("xorl %0, %0; testl $1, %1; jz 1f; incl %0; 1:" : "=&r"(bit) : "r"(i) : "cc");
        total += bit ? i : -1;
    }
    return total;
}

// These registers belong to the caller, which keeps its variables in them across the call.
__attribute__((noinline)) int overwrites_saved(int x) {
    asm("xorl %%ebx, %%ebx; xorl %%r12d, %%r12d; xorl %%r13d, %%r13d; xorl %%r14d, %%r14d;"
        "xorl %%r15d, %%r15d" : : : "rbx", "r12", "r13", "r14", "r15", "cc");
    return x + 1;
}

__attribute__((noinline)) int keeps_values(int a, int b, int c, int n) {
    int i;
    for (i = 0; i < n; i++) {
        a += overwrites_saved(b);
        b += c;
    }
    return a * 10000 + b * 100 + c;
}

int main() {
    unsigned long high;
    long low = wide_multiply(0x123456789abcdefUL, 0xfedcba987654321UL, &high);
    printf("%d %d %d\n", add(40, 2), add(-3, add(5, 6)), named(13));
    printf("%lx %lx\n", low, high);
    int first = in_memory(8);
    printf("%d %d", first, in_memory(-7));
    printf(" %d\n", counter);
    printf("%d %d\n", widths(0x12345), constants(6));
    printf("%d\n", everything_taken(1, 2, 3, 4, 5, 6));
    printf("%.1f %d\n", floats_kept(1.25, 0.5), rotated(1, 2, 3));
    printf("%d %d %d\n", calls(9), four_outputs(5), loop(10));
    printf("%d\n", keeps_values(1, 2, 3, 4));
    return 0;
}
