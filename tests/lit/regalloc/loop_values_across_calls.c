// More values live across a loop's call than registers survive it: those the loop reads keep
// theirs, and those only read after it go to slots.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// OUTPUT: 5680313
//
// EXIT: 0
// CHECK-LABEL: # run
// CHECK: jge
// CHECK-NOT: [rsp
// CHECK: jl
extern int printf(char* fmt, ...);

__attribute__((noinline)) long step(long x) { return (x & 0xffff) * 3 + 1; }

__attribute__((noinline)) long run(long* code, long n, long a, long b, long c, long d) {
    long e = a ^ b;
    long f = c ^ d;
    long g = a + d;
    long h = b * c;
    long total = 0;
    for (long i = 0; i < n; i++) {
        total += step(code[i] + total);
    }
    total += step(a) + step(b) * c + step(d) * e + step(f) * g + h;
    return total;
}

int main(void) {
    long code[50];
    for (int i = 0; i < 50; i++) {
        code[i] = i * 7;
    }
    printf("%ld\n", run(code, 50, 3, 5, 7, 11));
    return 0;
}
