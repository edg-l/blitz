// Vector loops in registers of 32 bytes, each half doing one round of the loop of 16-byte
// vectors that comes after it.
//
// FLAGS: -march=x86-64-v3
// RUN: %tinyc %s -march=x86-64-v3 --emit-asm 2>&1
// CHECK-LABEL: # add
// CHECK: vpaddd {{.*}}ymm
// CHECK: vzeroupper
// CHECK-LABEL: # total
// CHECK: vpaddd {{.*}}ymm
// CHECK: vextracti128
// CHECK-LABEL: # iota
// CHECK: vinserti128
// CHECK-LABEL: # scale
// CHECK: vmulps {{.*}}ymm
// CHECK-LABEL: # calls
// CHECK: vzeroupper
// CHECK: call

// OUTPUT: 3629278620 3629278620 3629278620 3629278620 3629278620 3 -50 0
// OUTPUT: 78982213 2129896967 2442676998 3642629789 3449492001 562 -50 1265
// OUTPUT: 1816986947 2470897166 503755517 1220963927 2783459139 1312 -50 5175
// OUTPUT: 729834088 2169501004 3830273248 4037861210 125971698 1607 -50 7378
// OUTPUT: 1175427286,2214113089,2903296248,419993668,3477955791,603251350,3251550819,3244255627,687069436,
// OUTPUT: 27
// EXIT: 27

int printf(const char *, ...);
int a[70], b[70], c[140];
unsigned char bytes[70];
float f[70];

__attribute__((noinline)) void add(int n) { for (int i = 0; i < n; i++) b[i] = a[i] + b[i] * 5; }
__attribute__((noinline)) int total(int n) { int s = 3; for (int i = 0; i < n; i++) s += a[i] ^ b[i]; return s; }
__attribute__((noinline)) void iota(int n) { for (int i = 0; i < n; i++) b[i] = i * 3 + a[i]; }
__attribute__((noinline)) void scale(int n, float k) { for (int i = 0; i < n; i++) f[i] = f[i] * k + 1.0f; }
__attribute__((noinline)) int least(int n) { int m = a[0]; for (int i = 0; i < n; i++) if (a[i] < m) m = a[i]; return m; }
__attribute__((noinline)) int sum_bytes(int n) { int s = 0; for (int i = 0; i < n; i++) s += bytes[i]; return s; }
__attribute__((noinline)) void records(int n) { for (int i = 0; i < n; i++) { c[2 * i] = a[i]; c[2 * i + 1] = b[i] - c[2 * i + 1]; } }
__attribute__((noinline)) void down(int n) { for (int i = n - 1; i >= 0; i--) b[i] = a[i] - i; }
// `to` may start a few elements behind `from`, closer than a register is wide.
__attribute__((noinline)) void near(int *to, int *from, int n) { for (int i = 0; i < n; i++) to[i] = from[i] + 1; }
__attribute__((noinline)) int calls(int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; printf("%d\n", s); return s; }

unsigned hash(void) {
    unsigned h = 7;
    for (int i = 0; i < 70; i++) h = h * 31 + a[i] + 3 * b[i] + (int)f[i];
    for (int i = 0; i < 140; i++) h = h * 31 + c[i];
    return h;
}

int main(void) {
    for (int i = 0; i < 70; i++) { a[i] = i * 37 % 101 - 50; b[i] = i; f[i] = i; bytes[i] = i * 5; }
    for (int n = 0; n < 70; n += 23) {
        add(n); printf("%u ", hash());
        iota(n); printf("%u ", hash());
        scale(n, 0.5f); printf("%u ", hash());
        records(n); printf("%u ", hash());
        down(n); printf("%u ", hash());
        printf("%d %d %d\n", total(n), least(n), sum_bytes(n));
    }
    for (int d = 1; d < 10; d++) { near(c + d, c, 60); near(c, c + d, 60); printf("%u,", hash()); }
    printf("\n");
    return calls(69) & 63;
}
