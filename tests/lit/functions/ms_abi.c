// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 45
// OUTPUT: 21 5.5
// OUTPUT: 72
// OUTPUT: 72
// `ms_abi` functions and calls beside the usual ones. tests/run_abi.sh checks the
// convention itself against cc.
extern int printf(char* fmt, ...);

// The fifth argument is above the return address and 32 bytes of shadow space, and
// printf may overwrite registers that the caller of `calls` expects back.
// CHECK-LABEL: # calls
// CHECK-DAG: push   rsi
// CHECK-DAG: push   rdi
// CHECK-DAG: movdqu XMMWORD PTR [rsp{{.*}}],xmm6
// CHECK-DAG: movdqu XMMWORD PTR [rsp{{.*}}],xmm15
// CHECK: call
// CHECK-DAG: movdqu xmm6,XMMWORD PTR [rsp
// CHECK-DAG: movdqu xmm15,XMMWORD PTR [rsp
// CHECK: ret
__attribute__((ms_abi, noinline)) int calls(int a, int b, int c, int d, int e) {
    printf("%d\n", a + e);
    return b + c + d;
}

// Each position has one register of either kind.
// CHECK-LABEL: # by_position
// CHECK: xmm1
// CHECK: ret
__attribute__((ms_abi, noinline)) double by_position(int a, double b, int c, double d) {
    return a + b + c + d;
}

// RDI and RSI survive an `ms_abi` call, so nothing saves them.
// CHECK-LABEL: # keeps
// CHECK-NOT: push   r
// CHECK: call
// CHECK: ret
__attribute__((noinline)) double keeps(int a, int b) {
    double r = by_position(a, 1.0, b, 1.5);
    return r + a + b - 3;
}

int main() {
    int r = calls(40, 6, 7, 8, 5);
    printf("%d %.1f\n", r, keeps(1, 2));
    printf("%d\n", calls(1, 2, 3, 4, 71) + 63);
    return 0;
}
