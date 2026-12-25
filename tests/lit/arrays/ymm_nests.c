// Nests done a vector of outer iterations at a time, two such vectors to a 32-byte
// register, in front of the nest of 16-byte vectors.
//
// FLAGS: -march=x86-64-v3
// RUN: %tinyc %s -march=x86-64-v3 --emit-asm 2>&1
// CHECK-LABEL: # multiply
// CHECK: vpbroadcastd ymm
// CHECK: vpmulld {{.*}}ymm
// CHECK-LABEL: # smooth
// CHECK: vmulps {{.*}}ymm
// CHECK-LABEL: # weigh
// CHECK: vinserti128
// CHECK: vzeroupper

// OUTPUT: 1995743658,1995743658
// OUTPUT: 1995743658,1995743658
// OUTPUT: 2256484769,2602443622
// OUTPUT: 4078077050,483036377
// OUTPUT: 1883077177,91133692
// OUTPUT: 1717172067,2183226778
// OUTPUT: 3811591912,2918200068
// OUTPUT: 4243762693,930943014
// OUTPUT: 532022836,2982075779
// OUTPUT: 3823831688,61967683
// OUTPUT: 2478587111,854980946
// OUTPUT: 3663856997,2421026926
// OUTPUT: 4134381392,1524487114
// OUTPUT: 676657803,4087596292
// OUTPUT: 1825284122,1830243100
// OUTPUT: 2217645820,4007446910
// OUTPUT: 2882288623,409219548
// OUTPUT: 3158286597,3854332468
// OUTPUT: 562600522,2522148754
// OUTPUT: 2180449565,236938990
// OUTPUT: 3811702512,1949078098
// OUTPUT: 3985186669,1475947120
// OUTPUT: 584382345,817600231
// OUTPUT: 873026374,3129698717
// OUTPUT: 2441969000,716140588
// OUTPUT: 306552960,589753028
// OUTPUT: 1194001946
// EXIT: 0

int printf(const char *, ...);
int a[640], b[640], c[640];
float x[640], y[40], k[8];

__attribute__((noinline)) void multiply(int *a, int *b, int *c, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            int sum = 0;
            for (int k = 0; k < n; k++) sum += a[i * n + k] * b[k * n + j];
            c[i * n + j] = sum;
        }
}

// The inner loop starts from what the outer iteration loads.
__attribute__((noinline)) void smooth(int n, int taps) {
    for (int j = 0; j < n; j++) {
        float s = y[j];
        for (int t = 0; t < taps; t++) s = s * 0.5f + x[j + t] * k[t];
        y[j] = s;
    }
}

// The outer counter itself is in the lanes.
__attribute__((noinline)) void weigh(int n, int m) {
    for (int j = 0; j < n; j++) {
        int s = j;
        for (int t = 0; t < m; t++) s = s * 3 + (b[t * 25 + j] ^ j);
        c[j] = s - j * 7;
    }
}

// The target starts `d` elements into what the inner loop reads.
__attribute__((noinline)) void near(int *to, int *from, int n, int m) {
    for (int j = 0; j < n; j++) {
        int s = 1;
        for (int t = 0; t < m; t++) s = s * 5 + from[t * 25 + j];
        to[j] = s;
    }
}

unsigned hash(void) {
    unsigned h = 7;
    for (int i = 0; i < 640; i++) h = h * 31 + a[i] + 3 * b[i] + 5 * c[i];
    for (int i = 0; i < 40; i++) h = h * 31 + (int)(y[i] * 64.0f);
    return h;
}

int main(void) {
    for (int i = 0; i < 640; i++) { a[i] = i * 37 % 101 - 50; b[i] = i * 11 % 67; x[i] = i % 13; }
    for (int i = 0; i < 40; i++) y[i] = i;
    for (int i = 0; i < 8; i++) k[i] = i - 3;
    for (int n = 0; n < 26; n++) {
        multiply(a, b, c, n);
        smooth(n, n & 7);
        printf("%u,", hash());
        weigh(n, n % 5);
        printf("%u\n", hash());
    }
    for (int d = 0; d < 80; d += 5) { near(b + d, b, 24, 3); near(b, b + d, 24, 3); }
    printf("%u\n", hash());
    return 0;
}
