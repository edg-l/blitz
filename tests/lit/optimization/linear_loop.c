// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// A loop that shifts two values together, with no loop around it, is computed at once: a CRC
// step over a byte kept apart from the remainder. One whose values do not act alike, or whose
// step carries, keeps its rounds.
//
// CHECK-LABEL: # low_first
// CHECK-NOT: {{jl|jb|jne|jmp}}
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*2]
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*2]
// CHECK: ret
// CHECK-LABEL: # high_first
// CHECK-NOT: {{jl|jb|jne|jmp}}
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK: PTR [{{[a-z0-9]+\+[a-z0-9]+}}*4]
// CHECK: ret
// CHECK-LABEL: # part
// CHECK-NOT: {{jl|jb|jne|jmp}}
// CHECK: ret
// CHECK-LABEL: # apart
// CHECK: {{jl|jb|jne}}
// CHECK-LABEL: # carries
// CHECK: {{jl|jb|jne}}
// CHECK-LABEL: # main
// OUTPUT: 513709129 1173321025 2894130238 145657564 2008881923
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) unsigned short low_first(unsigned char v, unsigned short c) {
    unsigned char i = 0, bit = 0, carry = 0;
    for (i = 0; i < 8; i++) {
        bit = (unsigned char)((v & 1) ^ ((unsigned char)c & 1));
        v >>= 1;
        if (bit == 1) {
            c ^= 0x4002;
            carry = 1;
        } else
            carry = 0;
        c >>= 1;
        if (carry)
            c |= 0x8000;
        else
            c &= 0x7fff;
    }
    return c;
}

__attribute__((noinline)) unsigned int high_first(unsigned char v, unsigned int c) {
    for (int i = 8; i > 0; i = i - 1) {
        unsigned int bit = ((unsigned int)v >> 7) ^ (c >> 31);
        v = (unsigned char)(v << 1);
        c = c << 1;
        if (bit) c = c ^ 0x04c11db7u;
    }
    return c;
}

// Five rounds read five bits of `v`, and what is left of it counts too.
__attribute__((noinline)) unsigned int part(unsigned char v, unsigned short c) {
    for (int i = 0; i < 5; i = i + 1) {
        unsigned int bit = (v ^ c) & 1;
        v = v >> 1;
        c = (unsigned short)((c >> 1) ^ (0u - bit & 0x8408u));
    }
    return c * 256u + v;
}

// Each bit of `v` flips another constant than the bit of `c` beside it.
__attribute__((noinline)) unsigned short apart(unsigned char v, unsigned short c) {
    for (int i = 0; i < 8; i = i + 1) {
        unsigned int one = 0u - (v & 1u) & 0x1021u;
        unsigned int two = 0u - (c & 1u) & 0x8408u;
        v = v >> 1;
        c = (unsigned short)((c >> 1) ^ one ^ two);
    }
    return c;
}

__attribute__((noinline)) unsigned int carries(unsigned char v, unsigned int c) {
    for (int i = 0; i < 8; i = i + 1) {
        c = (c >> 1) + ((v ^ c) & 1u) * 0xedb88320u;
        v = v >> 1;
    }
    return c;
}

int main(int argc, char** argv) {
    unsigned int a = 0, b = 0, d = 0, e = 0, f = 0;
    for (int i = 0; i < 3000; i = i + 1) {
        unsigned char v = (unsigned char)(i * 37 + (i >> 5));
        a = a * 31u + low_first(v, (unsigned short)(a + i));
        b = b * 31u + high_first(v, b + i);
        d = d * 31u + part(v, (unsigned short)(d + i));
        e = e * 31u + apart(v, (unsigned short)(e + i));
        f = f * 31u + carries(v, f + i);
    }
    printf("%u %u %u %u %u\n", a, b, d, e, f);
    return 0;
}
