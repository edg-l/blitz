// An interpreter's flag that no register is left for. Each case reads it, may set it anew, and
// joins the way back to the dispatch, so the flag passes a join of its own on every one.
// It lives in one slot: a case that leaves it alone reads it once and stores nothing.

// OUTPUT: 25
// OUTPUT: 13645
// OUTPUT: 37636
// OUTPUT: 41244
// OUTPUT: 301
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// CHECK-LABEL: # run
// CHECK: call
// CHECK: test   eax,eax
// CHECK-NEXT: jne
// CHECK-NEXT: movsxd

extern int printf(char* fmt, ...);

int calls = 0;

__attribute__((noinline)) int hook(int at) {
    calls = calls + at;
    return (calls & 7) == 3;
}

__attribute__((noinline)) int run(int* code, int* regs, int limit, int seed) {
    int flag = seed & 1;
    int pc = 1;
    int op = code[0];
    unsigned int a = seed;
    unsigned int b = seed + 1;
    unsigned int c = seed + 2;
    unsigned int d = seed + 3;
    unsigned int e = seed + 5;
    unsigned int f = seed + 7;
    unsigned int g = seed + 9;
    int steps = 0;
    while (steps < limit) {
        steps = steps + 1;
        switch (op) {
        case 0:
            a = a + b; b = b ^ d; c = c + e; d = d + a; e = e ^ c; f = f + a; g = g ^ f;
            if (flag) { flag = hook(a & 3); }
            op = code[pc];
            pc = pc + 1;
            break;
        case 1:
            b = b ^ (c + regs[a & 7]); d = d + b; e = e + c; a = a ^ d; c = c + e; g = g + b; f = f ^ g;
            if (flag) { flag = hook(b & 3); }
            op = code[pc];
            pc = pc + 1;
            break;
        case 2:
            c = c + d * 3; a = a ^ e; b = b + c; d = d ^ a; e = e + b; f = f ^ c; g = g + f;
            regs[c & 7] = e;
            if (flag) { flag = hook(c & 3); }
            op = code[pc];
            pc = pc + 1;
            break;
        case 3:
            a = a + hook(b & 3);
            d = d - e; e = e ^ a; a = a + c; b = b + d; c = c ^ b; g = g ^ d; f = f + g;
            if (flag) { flag = hook(d & 3); }
            op = code[pc];
            pc = pc + 1;
            break;
        case 4:
            e = e + (a & 15); a = a + d; d = d ^ b; b = b + e; c = c ^ a; f = f + e; g = g ^ f;
            flag = hook(e & 3);
            op = code[pc];
            pc = pc + 1;
            break;
        default:
            c = c + hook(d & 3);
            pc = 1;
            op = code[0];
            break;
        }
    }
    return ((a ^ b) + (c ^ d) + (e ^ f) + g + flag) & 65535;
}

int main() {
    int code[8];
    int regs[8];
    for (int i = 0; i < 8; i = i + 1) {
        code[i] = (i * 5 + 2) % 6;
        regs[i] = i * 11;
    }
    code[7] = 9;
    printf("%d\n", run(code, regs, 0, 3));
    printf("%d\n", run(code, regs, 7, 4));
    printf("%d\n", run(code, regs, 1000, 5));
    printf("%d\n", run(code, regs, 501, 8));
    printf("%d\n", calls);
    return 0;
}
