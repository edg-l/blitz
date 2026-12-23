// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// A narrow element computed from a wider value: in lanes twice as wide, packed again.

extern int printf(char* fmt, ...);

__attribute__((noinline)) void mix(unsigned char* out, unsigned char* a, unsigned char* b, int n, int w) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (a[i] * w + b[i] * (256 - w)) >> 8;
    }
}

// Signed samples and a negative product: the lanes are extended by sign.
__attribute__((noinline)) void gain(short* out, short* in, int n, int g) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (in[i] * g + 16384) >> 15;
    }
}

// Every bit of the byte comes from below the shift's end, and the sum passes 16 bits.
__attribute__((noinline)) void middle(unsigned char* out, unsigned char* a, unsigned char* b, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (a[i] * b[i] * 5 - 700) >> 3;
    }
}

// The low byte of a product.
__attribute__((noinline)) void product(unsigned char* out, unsigned char* a, unsigned char* b, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = a[i] * b[i];
    }
}

// The ninth bit up needs more than twice a byte, and the loop stays scalar.
__attribute__((noinline)) void high(unsigned char* out, unsigned char* a, unsigned char* b, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (a[i] * b[i] * 9) >> 9;
    }
}

int main(int argc, char** argv) {
    unsigned char a[64];
    unsigned char b[64];
    unsigned char out[64];
    short in[64];
    short s[64];
    for (int i = 0; i < 64; i = i + 1) {
        a[i] = (i * 37 + argc) & 255;
        b[i] = (255 - i * 11) & 255;
        in[i] = (i * 2039 - 32768) * argc;
        s[i] = 0;
        out[i] = 0;
    }
    long h = 0;
    mix(out, a, b, 61, 200);
    for (int i = 0; i < 64; i = i + 1) { h = (h * 31 + out[i]) & 1048575; }
    printf("%ld\n", h);
    gain(s, in, 61, -29000);
    for (int i = 0; i < 64; i = i + 1) { h = (h * 31 + s[i]) & 1048575; }
    printf("%ld %d %d\n", h, s[0], s[60]);
    middle(out, a, b, 61);
    for (int i = 0; i < 64; i = i + 1) { h = (h * 31 + out[i]) & 1048575; }
    printf("%ld\n", h);
    product(out, a, b, 61);
    for (int i = 0; i < 64; i = i + 1) { h = (h * 31 + out[i]) & 1048575; }
    printf("%ld\n", h);
    high(out, a, b, 61);
    for (int i = 0; i < 64; i = i + 1) { h = (h * 31 + out[i]) & 1048575; }
    printf("%ld\n", h);
    return 0;
}

// CHECK-LABEL: # mix
// CHECK: pmullw
// CHECK: packuswb
// CHECK-LABEL: # gain
// CHECK: packssdw
// CHECK-LABEL: # middle
// CHECK: packuswb
// CHECK-LABEL: # product
// CHECK: pmullw
// CHECK: packuswb
// CHECK-LABEL: # high
// CHECK-NOT: pack
// CHECK-LABEL: # main

// OUTPUT: 905604
// OUTPUT: 668435 29000 -21272
// OUTPUT: 531062
// OUTPUT: 339745
// OUTPUT: 217411
// EXIT: 0
