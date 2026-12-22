// A loop's next index, computed after the last read of the index it replaces.
//
// `total` and `sum_to` are the shapes the asm checks read: no copy on the back
// edge, which would also turn the closing branch into a `jmp`. `total` loads a
// byte and widens it, which takes one `movzx`. `swap` steps two values from each
// other, where one of them needs a copy whatever the order. `behind` stores
// through the old index and loads through it again.

// PASSES: -vectorize
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # total
// CHECK: movzx
// CHECK-NOT: movzx
// CHECK-NOT: jmp
// CHECK: jl
// CHECK: ret
// CHECK-LABEL: # sum_to
// CHECK-NOT: jmp
// CHECK: jl
// CHECK: ret
// CHECK-LABEL: # swap
// CHECK-LABEL: # behind
// CHECK-NOT: mov    eax,eax
// CHECK-LABEL: # place
// CHECK: lea    rax,[rdi+rsi*8+0x10]
// OUTPUT: 7270
// OUTPUT: 7200
// OUTPUT: 5050
// OUTPUT: 48717
// OUTPUT: 1040
// EXIT: 0

extern int printf(char* fmt, ...);

unsigned char data[64];

__attribute__((noinline)) int total(unsigned char* p, long n) {
    int h = 0;
    for (long i = 0; i < n; i = i + 1) {
        h = h + p[i];
    }
    return h;
}

__attribute__((noinline)) long sum_to(long n) {
    long s = 0;
    long i = 1;
    do {
        s = s + i;
        i = i + 1;
    } while (i < n);
    return s;
}

__attribute__((noinline)) int swap(int n) {
    int a = 1;
    int b = 2;
    for (int i = 0; i < n; i = i + 1) {
        int t = a;
        a = b;
        b = (t + b) & 65535;
    }
    return a * 3 + b;
}

__attribute__((noinline)) int behind(unsigned char* p, int n) {
    int s = 0;
    for (int i = 0; i < n; i = i + 1) {
        p[i] = (unsigned char)(i * 7);
        s = s + p[i] + p[(i + 5) & 63];
    }
    return s;
}

__attribute__((noinline)) long place(long base, long i) {
    return base + i * 8 + 16;
}

int main() {
    printf("%d\n", behind(data, 64));
    printf("%d\n", total(data, 64));
    printf("%ld\n", sum_to(101));
    printf("%d\n", swap(40));
    printf("%ld\n", place(1000, 3));
    return 0;
}
