// `section` and `aligned` on functions and global variables. The linker gives the ends of a
// section whose name is a C identifier, so what is in one can be counted.
//
// OUTPUT: 3 entries, sum 60
// OUTPUT: 16 zeros
// OUTPUT: page 0 0, line 0, byte 7
// OUTPUT: code 1 1
// OUTPUT: 21 42 3
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((section("table"))) int first = 10;
int second __attribute__((section("table"))) = 20;
__attribute__((section("table"))) int third __attribute__((aligned(4))) = 30;
extern int __start_table[3];
extern int __stop_table[3];

// Never given a value, on its own in a section.
__attribute__((section("zeros"))) int cleared[16];
extern int __start_zeros[16];
extern int __stop_zeros[16];

char small = 7;
long page[512] __attribute__((aligned(4096)));
__attribute__((aligned(4096), section("pages"))) long own_page[512];
__attribute__((aligned(64))) char line = 1;

__attribute__((noinline, section("hooks"))) int hook(int x) {
    return x * 3;
}

// Calls out of its section, and into it.
__attribute__((section("hooks"), noinline, aligned(256))) int outer(int x) {
    int sum = 0;
    for (int i = 0; i < x; i++) {
        sum = sum + hook(i);
    }
    return sum * 2;
}
extern char __start_hooks[1];
extern char __stop_hooks[1];

__attribute__((naked, noinline, section("hooks"))) int three(void) {
    asm("movl $3, %eax; ret");
}

int main(void) {
    int count = 0;
    int sum = 0;
    for (int* p = &__start_table[0]; p < &__stop_table[0]; p++) {
        count = count + 1;
        sum = sum + *p;
    }
    printf("%d entries, sum %d\n", count, sum);
    int zeros = 0;
    for (int* p = &__start_zeros[0]; p < &__stop_zeros[0]; p++) {
        zeros = zeros + (*p == 0);
    }
    printf("%d zeros\n", zeros);
    int in_page = (int)((long)&page[0] & 4095);
    int in_own = (int)((long)&own_page[0] & 4095);
    printf("page %d %d, line %d, byte %d\n", in_page, in_own, (int)((long)&line & 63), small);
    int holds_code = &__start_hooks[0] < &__stop_hooks[0];
    printf("code %d %d\n", holds_code, ((long)&__start_hooks[0] & 255) == 0);
    printf("%d %d %d\n", hook(7), outer(4) + 6, three());
    return 0;
}
