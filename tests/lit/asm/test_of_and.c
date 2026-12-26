// A masked value compared with zero is one `test`, of the narrowest type the mask reads.

// OUTPUT: 10110 10010 01111 00110
// OUTPUT: 3 260 0 -1
// OUTPUT: 1 0 1 1 0 0
// EXIT: 0

// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// CHECK-LABEL: # low_bits
// CHECK: test   dil,0xf
// CHECK-LABEL: # of_byte
// CHECK-NOT: movzx
// CHECK: test   dil,0x40
// CHECK-LABEL: # both
// CHECK: test   edi,esi
// CHECK-LABEL: # wide
// CHECK: test   {{[a-z0-9]+}},0x1000
// CHECK-LABEL: # top_of_byte
// CHECK: test   {{[a-z0-9]+}},0x80
// CHECK-LABEL: # kept
// CHECK: and
// CHECK-NOT: test
// CHECK: je

extern int printf(char* fmt, ...);

__attribute__((noinline)) int low_bits(int x) { if ((x & 15) == 0) { return 1; } return 0; }
__attribute__((noinline)) int of_byte(unsigned char x) { if (x & 64) { return 1; } return 0; }
__attribute__((noinline)) int both(int x, int y) { if (x & y) { return 1; } return 0; }
__attribute__((noinline)) int wide(long x) { if (x & 4096) { return 1; } return 0; }
__attribute__((noinline)) int top_of_byte(signed char x) { if ((x & 128) > 0) { return 1; } return 0; }

// The masked value is wanted too.
__attribute__((noinline)) int kept(int x, int y) {
    int m = x & y;
    if (m == 0) { return 0; }
    return m;
}

// Conditions that read the sign: a mask with the top bit in it, and one without.
__attribute__((noinline)) int negative(int x) { if ((x & -16) < 0) { return 1; } return 0; }
__attribute__((noinline)) int positive(int x) { if ((x & 127) > 0) { return 1; } return 0; }
__attribute__((noinline)) int byte_sign(signed char x) { if ((x & -2) < 0) { return 1; } return 0; }

int main() {
    int v[5];
    v[0] = 64; v[1] = 4097; v[2] = 128; v[3] = 4304; v[4] = 15;
    for (int f = 0; f < 4; f = f + 1) {
        for (int i = 0; i < 5; i = i + 1) {
            int r;
            if (f == 0) { r = low_bits(v[i]); }
            else if (f == 1) { r = of_byte((unsigned char)v[i]); }
            else if (f == 2) { r = both(v[i], 4225); }
            else { r = top_of_byte((signed char)v[i]); }
            printf("%d", r);
        }
        if (f < 3) { printf(" "); }
    }
    printf("\n%d %d %d %d\n", kept(7, 3), kept(268, 4356), kept(8, 7), kept(-1, -1));
    printf("%d %d %d %d %d %d\n", negative(-5), negative(5), positive(1), byte_sign((signed char)-3), positive(128), wide(4294967296));
    return 0;
}
