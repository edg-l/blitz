// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// Eight shift-and-xor steps become two table lookups, whatever way they are written, and
// chains that two tables cannot say keep their steps.
//
// CHECK-LABEL: # reflected
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK-LABEL: # msb_first
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*2]
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*2]
// CHECK-LABEL: # masked
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK-LABEL: # wide
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*8]
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*8]
// CHECK-LABEL: # xorshift
// CHECK-NOT: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK-LABEL: # carries
// CHECK-NOT: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK-LABEL: # watched
// CHECK-NOT: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK-LABEL: # main
// OUTPUT: 4290438665 48680 3270541986
// OUTPUT: 4772230180186125658 746858951
// OUTPUT: 1732289174 1005569633
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) unsigned int reflected(unsigned char* data, int n) {
    unsigned int c = 4294967295u;
    for (int i = 0; i < n; i = i + 1) {
        c = c ^ data[i];
        for (int k = 0; k < 8; k = k + 1) {
            if (c & 1) { c = (c >> 1) ^ 3988292384u; } else { c = c >> 1; }
        }
    }
    return c ^ 4294967295u;
}

__attribute__((noinline)) unsigned short msb_first(unsigned char* data, int n) {
    unsigned short c = 65535;
    for (int i = 0; i < n; i = i + 1) {
        c = (unsigned short)(c ^ (data[i] << 8));
        for (int k = 0; k < 8; k = k + 1) {
            if (c & 32768) { c = (unsigned short)((c << 1) ^ 4129); } else { c = (unsigned short)(c << 1); }
        }
    }
    return c;
}

__attribute__((noinline)) unsigned int masked(unsigned char* data, int n) {
    unsigned int c = 4294967295u;
    for (int i = 0; i < n; i = i + 1) {
        c = c ^ data[i];
        for (int k = 0; k < 8; k = k + 1) {
            c = (c >> 1) ^ ((0u - (c & 1u)) & 2197175160u);
        }
    }
    return c;
}

__attribute__((noinline)) unsigned long wide(unsigned char* data, int n) {
    unsigned long c = 0;
    for (int i = 0; i < n; i = i + 1) {
        c = c ^ (unsigned long)data[i];
        for (int k = 0; k < 8; k = k + 1) {
            if (c & 1ul) { c = (c >> 1) ^ 14514072000185962306ul; } else { c = c >> 1; }
        }
    }
    return c;
}

// Every bit of the result mixes bits from the whole word.
__attribute__((noinline)) unsigned int xorshift(unsigned int c, int n) {
    for (int i = 0; i < n; i = i + 1) {
        c = c ^ (c << 13);
        c = c ^ (c >> 17);
        c = c ^ (c << 5);
    }
    return c;
}

__attribute__((noinline)) unsigned int carries(unsigned char* data, int n) {
    unsigned int c = 1;
    for (int i = 0; i < n; i = i + 1) {
        c = c ^ data[i];
        for (int k = 0; k < 8; k = k + 1) {
            if (c & 1) { c = (c >> 1) + 3988292384u; } else { c = c >> 1; }
        }
    }
    return c;
}

// The steps are read, so they are computed anyway.
__attribute__((noinline)) unsigned int watched(unsigned char* data, int n) {
    unsigned int c = 4294967295u;
    unsigned int seen = 0;
    for (int i = 0; i < n; i = i + 1) {
        c = c ^ data[i];
        for (int k = 0; k < 8; k = k + 1) {
            if (c & 1) { c = (c >> 1) ^ 3988292384u; } else { c = c >> 1; }
            seen = seen + c;
        }
    }
    return c ^ seen;
}

int main(void) {
    unsigned char data[64];
    for (int i = 0; i < 64; i = i + 1) { data[i] = (unsigned char)(i * 37 + 11); }
    printf("%u %d %u\n", reflected(data, 64), (int)msb_first(data, 64), masked(data, 64));
    printf("%lu %u\n", wide(data, 64), xorshift(2463534242u, 9));
    printf("%u %u\n", carries(data, 64), watched(data, 64));
    return 0;
}
