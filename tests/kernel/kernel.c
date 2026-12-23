// A kernel for QEMU, all of it compiled by tinyc. It runs in the top 2 GiB of the address
// space, as Linux does, where an address cut to 32 bits is a wrong one. It takes timer
// interrupts while functions with small frames work, and checks that the interrupts left
// them alone. What it finds goes to the serial port, and the machine is turned off with an
// exit status that says whether all is well.
//
// The CPU starts out with SSE turned off, so an SSE instruction anywhere is a fault, and
// an interrupt handler runs on the stack of what it interrupts, so anything below RSP is
// overwritten.

// Three levels of a table each, which the CPU wants at the start of a page.
long page_tables[1536] __attribute__((aligned(4096)));
long idt[512] __attribute__((aligned(16)));
long stack[2048] __attribute__((aligned(16)));

volatile int ticks;
volatile int faults;
// The limit and the address that `lidt` reads, as the 10 bytes behind the padding.
short idt_pointer[8];

// 32-bit code, without paging and at its physical address, where the linker script puts it.
// Everything else is linked KERNEL = 0xFFFFFFFF80000000 above where it is loaded, so an
// address of it plus 0x80000000 is the physical one. This maps the first GiB in 2 MiB pages,
// both onto itself and at KERNEL, turns on 64-bit mode and goes on in `enter`.
__attribute__((naked, section(".boot"))) void start(void) {
    asm(".code32\n"
        "cli\n"
        "movl $page_tables + 0x80000000, %ebx\n"
        "leal 0x1003(%ebx), %eax\n"
        "movl %eax, (%ebx)\n"
        "movl %eax, 0xFF8(%ebx)\n"        // Entry 511: the top 512 GiB.
        "leal 0x2003(%ebx), %eax\n"
        "movl %eax, 0x1000(%ebx)\n"
        "movl %eax, 0x1FF0(%ebx)\n"       // Entry 510: the second GiB from the top.
        "leal 0x2000(%ebx), %edi\n"
        "movl $0x83, %eax\n"
        "1: movl %eax, (%edi)\n"
        "addl $8, %edi\n"
        "addl $0x200000, %eax\n"
        "cmpl $0x40000083, %eax\n"
        "jne 1b\n"
        "movl %ebx, %cr3\n"
        "movl $0x20, %eax\n"          // CR4.PAE, and no CR4.OSFXSR
        "movl %eax, %cr4\n"
        "movl $0xC0000080, %ecx\n"    // EFER.LME
        "rdmsr\n"
        "orl $0x100, %eax\n"
        "wrmsr\n"
        "movl $0x80000011, %eax\n"    // CR0.PG, CR0.ET and CR0.PE
        "movl %eax, %cr0\n"
        "lgdt 3f\n"
        "ljmp $8, $4f\n"
        ".balign 8\n"
        "2: .quad 0, 0x00209A0000000000, 0x0000920000000000\n"
        "3: .word 23\n"
        ".long 2b\n"
        ".code64\n"
        "4: movq $enter, %rax\n"
        "jmp *%rax\n");
}

__attribute__((naked)) void enter(void) {
    asm("movw $16, %ax\n"
        "movw %ax, %ds\n"
        "movw %ax, %es\n"
        "movw %ax, %ss\n"
        "movq $stack + 16384, %rsp\n"
        "xorl %ebp, %ebp\n"
        "call main\n"
        "1: hlt\n"
        "jmp 1b\n");
}

void outb(int port, int value) {
    asm volatile("outb %b0, %w1" : : "a"(value), "Nd"(port));
}

int inb(int port) {
    unsigned char value;
    asm volatile("inb %w1, %0" : "=a"(value) : "Nd"(port));
    return value;
}

void load_idt(short* pointer) {
    asm volatile("lidt (%0)" : : "r"(pointer) : "memory");
}

void interrupts_on(void) {
    asm volatile("sti");
}

void interrupts_off(void) {
    asm volatile("cli");
}

// What an interrupt goes through: a C function may change these registers.
__attribute__((naked)) void timer_entry(void) {
    asm("pushq %rax; pushq %rcx; pushq %rdx; pushq %rsi; pushq %rdi\n"
        "pushq %r8; pushq %r9; pushq %r10; pushq %r11; cld\n"
        "call timer\n"
        "popq %r11; popq %r10; popq %r9; popq %r8\n"
        "popq %rdi; popq %rsi; popq %rdx; popq %rcx; popq %rax\n"
        "iretq");
}

// Any fault ends the run.
__attribute__((naked)) void fault_entry(void) {
    asm("andq $-16, %rsp; call fault");
}

long timer_address(void) {
    long address;
    asm("movq $timer_entry, %0" : "=r"(address));
    return address;
}

long fault_address(void) {
    long address;
    asm("movq $fault_entry, %0" : "=r"(address));
    return address;
}

void put(int c) {
    while ((inb(0x3FD) & 0x20) == 0) {
    }
    outb(0x3F8, c);
}

void print(char* text) {
    for (int i = 0; text[i] != 0; i++) {
        put(text[i]);
    }
}

void print_number(long n) {
    if (n < 0) {
        put('-');
        n = -n;
    }
    if (n >= 10) {
        print_number(n / 10);
    }
    put((int)('0' + n % 10));
}

// QEMU's isa-debug-exit device: the status it exits with is 2 * code + 1.
void power_off(int code) {
    outb(0xF4, code);
}

void fault(void) {
    print("fault\n");
    power_off(2);
}

void timer(void) {
    ticks = ticks + 1;
    outb(0x20, 0x20);
}

void set_gate(int vector, long handler) {
    idt[vector * 2] = (handler & 0xFFFF) | (8L << 16) | (0x8EL << 40)
        | ((handler >> 16 & 0xFFFF) << 48);
    idt[vector * 2 + 1] = handler >> 32;
}

void set_up_interrupts(void) {
    long fault_handler = fault_address();
    for (int i = 0; i < 256; i++) {
        set_gate(i, fault_handler);
    }
    set_gate(32, timer_address());
    long table = (long)&idt[0];
    idt_pointer[3] = (short)4095;
    for (int i = 0; i < 4; i++) {
        idt_pointer[4 + i] = (short)(table >> (16 * i));
    }
    load_idt(&idt_pointer[3]);
    // The interrupt controller: vectors from 32 on, and only the timer let through.
    outb(0x20, 0x11);
    outb(0xA0, 0x11);
    outb(0x21, 32);
    outb(0xA1, 40);
    outb(0x21, 4);
    outb(0xA1, 2);
    outb(0x21, 1);
    outb(0xA1, 1);
    outb(0x21, 0xFE);
    outb(0xA1, 0xFF);
    // The timer, 10,000 times a second.
    outb(0x43, 0x34);
    outb(0x40, 119);
    outb(0x40, 0);
}

// Small enough a frame for the red zone at -O1, and calls nothing.
__attribute__((noinline)) int in_frame(int seed) {
    int t[8];
    for (int i = 0; i < 8; i++) {
        t[i] = seed + i;
    }
    for (int i = 0; i < 400; i++) {
        t[i & 7] = t[i & 7] * 3 + t[(i + 5) & 7];
    }
    return t[0] ^ t[seed & 7];
}

// The same at -O0, where every value has a slot. QEMU's emulator takes an interrupt only
// where a block ends, so one has to end while the array is in use.
__attribute__((noinline)) int in_small_frame(int a) {
    int t[2];
    t[0] = a;
    if (a & 1) {
        t[0] = a;
    }
    return t[0];
}

int main(void) {
    outb(0x3F9, 0);
    print("hello from a kernel compiled by blitz\n");
    set_up_interrupts();
    int expected = in_frame(7);
    int wrong = 0;
    long rounds = 0;
    interrupts_on();
    while (ticks < 2000) {
        if (in_frame(7) != expected) {
            wrong = wrong + 1;
        }
        for (int i = 0; i < 100; i++) {
            if (in_small_frame(i) != i) {
                wrong = wrong + 1;
            }
        }
        rounds = rounds + 1;
    }
    interrupts_off();
    print("2000 timer interrupts, ");
    print_number(wrong);
    print(" results overwritten\n");
    if (rounds < 10) {
        print("too few rounds to tell\n");
        wrong = 1;
    }
    power_off(wrong != 0);
    return 0;
}
