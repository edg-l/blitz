// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// RUN: %tinyc %s -o %t && %t

// More variables than registers cross every join of a loop around a switch. Each keeps one
// place in the frame, so no case copies the others from slot to slot.

// CHECK-LABEL: # decode
// CHECK-NOT: sub    rsp,0x{{[0-9a-f][0-9a-f][0-9a-f]}}
// CHECK: sub    rsp,0x
// CHECK-LABEL: # main

// OUTPUT: 2293422899
// OUTPUT: 3017879170 1234 77

int printf(const char *, ...);

__attribute__((noinline)) unsigned decode(const unsigned char *in, int n, unsigned *out) {
    unsigned a = 1, b = 2, c = 3, d = 4, e = 5, f = 6, g = 7, h = 8;
    unsigned i = 9, j = 10, k = 11, l = 12, m = 13, o = 14, p = 15, q = 16;
    int state = 0;
    for (int at = 0; at < n; at++) {
        unsigned x = in[at];
        switch (state) {
        case 0: a += x * b; if (x & 1) c ^= a; state = x % 7; break;
        case 1: d = d * 3 + x; if (x & 2) e += d; state = (x >> 1) % 7; break;
        case 2: f ^= g + x; g = h; h = f + 1; state = (x >> 2) % 7; break;
        case 3: i += j; if (i > 1000) i -= x; j ^= x; state = (x >> 3) % 7; break;
        case 4: k = l + x; l = m; m = k * 5; state = (x + 1) % 7; break;
        case 5: o -= x; if (o & 4) { p = q; q = o; } state = (x + 2) % 7; break;
        default: b = a ^ x; q += p; state = (x + 3) % 7; break;
        }
    }
    out[0] = a + b * 3 + c * 5 + d * 7 + e * 11 + f * 13;
    return g + h * 3 + i * 5 + j * 7 + k * 11 + l * 13 + m * 17 + o * 19 + p * 23 + q * 29;
}

// Two values trade slots on the way round, so neither may overwrite the other.
__attribute__((noinline)) int swap(int n, int *out) {
    int a = 1234, b = 77, c = 3, d = 4, e = 5, f = 6, g = 7, h = 8, i = 9, j = 10, k = 11, l = 12;
    for (int r = 0; r < n; r++) {
        int t = a; a = b; b = t;
        c += d; d ^= e; e += f; f ^= g; g += h; h ^= i; i += j; j ^= k; k += l; l ^= c;
        if (r % 3 == 0) printf("%s", "");
    }
    out[0] = a;
    out[1] = b;
    return c + d + e + f + g + h + i + j + k + l;
}

int main(void) {
    unsigned char in[997];
    unsigned x = 12345, first;
    for (int i = 0; i < 997; i++) { x = x * 1103515245 + 12345; in[i] = x >> 16; }
    unsigned second = decode(in, 997, &first);
    printf("%u\n", first);
    int out[2];
    swap(100, out);
    printf("%u %d %d\n", second, out[0], out[1]);
    return 0;
}
