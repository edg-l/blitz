// Code an interrupt can land in: nothing is kept below RSP, and no loop is vectorized,
// since a kernel leaves the SSE registers to the programs it runs.
//
// FLAGS: -O1 -mno-red-zone -mno-sse
// RUN: %tinyc %s -O1 -mno-red-zone -mno-sse --emit-asm 2>&1
// CHECK-NOT: xmm
// CHECK-NOT: [rsp-
// OUTPUT: 496 1023 30

extern int printf(char* fmt, ...);

__attribute__((noinline)) int sum(int* a, int n) {
    int total = 0;
    for (int i = 0; i < n; i++) {
        total = total + a[i];
    }
    return total;
}

__attribute__((noinline)) void fill(int* a, int n, int v) {
    for (int i = 0; i < n; i++) {
        a[i] = v + i;
    }
}

__attribute__((noinline)) int in_frame(int i) {
    int t[6];
    for (int k = 0; k < 6; k++) {
        t[k] = k * i;
    }
    return t[i & 5] + t[(i + 1) & 5] + t[(i + 2) & 5];
}

int main() {
    int a[64];
    fill(a, 32, 0);
    int first = sum(a, 32);
    fill(a, 31, 18);
    printf("%d %d %d\n", first, sum(a, 31), in_frame(3));
    return 0;
}
