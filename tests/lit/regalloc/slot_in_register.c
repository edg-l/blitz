// A value that was spilled where registers ran out is read from a register again in the loop
// behind, where there is room for it.

// OUTPUT: -753052546030038124 -3393067968232806300
// OUTPUT: 248356281075574 143253935095
// OUTPUT: 5.013672
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// CHECK-LABEL: # scan
// CHECK: imul
// CHECK: jge
// CHECK-NOT: [rsp
// CHECK: shl
// CHECK-NOT: [rsp
// CHECK: jl
// CHECK-LABEL: # floats

extern int printf(char* fmt, ...);

// Sixteen values are needed at once in front of the loop, and four inside it.
__attribute__((noinline)) long scan(long* v, long n, long k, long step) {
    long a = v[0]; long b = v[1]; long c = v[2]; long d = v[3];
    long e = v[4]; long f = v[5]; long g = v[6]; long h = v[7];
    long i = v[8]; long j = v[9]; long l = v[10]; long m = v[11];
    long s = (a ^ b) + (b ^ c) * (c ^ d) + (d ^ e) * (e ^ f) + (f ^ g) * (g ^ h);
    s = s + (h ^ i) * (i ^ j) + (j ^ l) * (l ^ m) + (a ^ m) * (b ^ l) + (c ^ j) * (d ^ i);
    s = s + (e ^ h) * (a ^ g) + (f ^ m) * (b ^ i) + (c ^ l) * (e ^ j);
    for (long x = 0; x < n; x = x + step) {
        s = s * 31 + (v[x] ^ k);
    }
    return s;
}

// A slot written in the loop, one read behind a call in it, and one read on one way only.
__attribute__((noinline)) long id(long x) { return x; }
__attribute__((noinline)) long mixed(long* v, long n, long k) {
    long a = v[0]; long b = v[1]; long c = v[2]; long d = v[3];
    long e = v[4]; long f = v[5]; long g = v[6];
    long s = 0;
    for (long x = 0; x < n; x = x + 1) {
        if ((v[x] & 3) == 0) { a = a + id(b); }
        else if ((v[x] & 3) == 1) { c = c * 3 + d; }
        for (long y = 0; y < 3; y = y + 1) { s = s + (v[y] ^ e) * k; }
        s = s ^ a; e = e + f;
    }
    return s + a + b + c + d + e + f + g;
}

__attribute__((noinline)) double one(double x) { return x + 1.0; }
__attribute__((noinline)) double floats(double* v, int n) {
    double a = v[0]; double b = v[1]; double c = v[2];
    double s = one(a);
    for (int x = 0; x < n; x = x + 1) { s = s * a + v[x] * b - c; }
    return s + one(b) + a + b + c;
}

int main() {
    long v[32]; double w[8];
    for (int i = 0; i < 32; i = i + 1) { v[i] = (long)i * 2654435761 + 7; }
    for (int i = 0; i < 8; i = i + 1) { w[i] = i * 0.25 + 0.5; }
    printf("%ld %ld\n", scan(v, 32, 5, 1), scan(v, 0, 5, 3));
    printf("%ld %ld\n", mixed(v, 32, 9), mixed(v, 1, 2));
    printf("%.6f\n", floats(w, 8));
    return 0;
}
