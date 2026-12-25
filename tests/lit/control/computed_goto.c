// Labels as values: an interpreter whose table of them is static, and a jump to one of three.
//
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # run
// CHECK: jmp {{ *}}QWORD PTR

// OUTPUT: 0 5230176601 3922632330
// OUTPUT: 0 141214768240 286352168808
// OUTPUT: 286352168808
// OUTPUT: 12
// OUTPUT: 101
// OUTPUT: -8
// OUTPUT: -18
// OUTPUT: -28
// OUTPUT: 41
// OUTPUT: 51
// EXIT: 0

int printf(const char *, ...);
enum { PUSH, ADD, MUL, DEC, JNZ, PRINT, HALT };
__attribute__((noinline)) long run(const int *code, long acc) {
    static const void *const table[] = {&&push, &&add, &&mul, &&dec, &&jnz, &&print, &&halt};
    long n = 0, total = 0; const int *pc = code;
    goto *table[*pc++];
push: n = *pc++; goto *table[*pc++];
add: total += n * acc; goto *table[*pc++];
mul: acc = acc * 3 + 1; goto *table[*pc++];
dec: n--; goto *table[*pc++];
jnz: { int off = *pc++; if (n) pc += off; } goto *table[*pc++];
print: printf("%ld %ld %ld\n", n, acc, total); goto *table[*pc++];
halt: return total + n;
}
__attribute__((noinline)) int pick(int k) {
    void *where = k > 3 ? &&big : k == 0 ? &&zero : &&small;
    int tries = 0;
again:
    tries++;
    goto *where;
zero: return 100 + tries;
small: k = -k; where = &&big; if (tries < 3) goto again;
big: return k * 10 + tries;
}
int main(void) {
    int code[] = {PUSH, 20, ADD, MUL, DEC, JNZ, -5, PRINT, PUSH, 3, MUL, ADD, DEC, JNZ, -5, PRINT, HALT};
    code[6] = -5; code[14] = -5;
    printf("%ld\n", run(code, 1));
    for (int i = -1; i < 6; i++) printf("%d\n", pick(i));
    return 0;
}
