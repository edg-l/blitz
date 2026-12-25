// A loop's float total that is read after a call in the loop. The call takes every XMM
// register, so the block parameter lives in a stack slot: predecessors store their argument
// there and each use reloads it.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// CHECK: call
// CHECK: movsd  {{xmm[0-9]+}},QWORD PTR [rsp
// CHECK: movsd  QWORD PTR [rsp{{.*}},xmm
// OUTPUT: 93.000000
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline))
double add_one(double x) {
    return x + 1.0;
}

int main() {
    double acc = 0.0;
    int i = 0;
    while (i < 5) {
        acc = acc + add_one(acc);
        i = i + 1;
    }
    acc = acc * 3.0;
    printf("%f\n", acc);
    return 0;
}
