// A unit-stride byte fill becomes a sixteen-byte one, with the byte broadcast
// into all sixteen lanes once in the preheader.
//
// The filled range starts at 40 and ends at 200, so the vector loop covers
// [40, 200) exactly -- 160 is ten whole vectors -- and the tail is empty. The
// zeroing loop above it is a fill too, and is vectorized for the same reason.

// OUTPUT: 1120
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    unsigned char buf[256];
    int i = 0;
    for (i = 0; i < 256; i = i + 1) {
        buf[i] = (unsigned char)0;
    }
    int v = (argc * 7) & 127;
    for (i = 40; i < 200; i = i + 1) {
        buf[i] = (unsigned char)v;
    }
    int s = 0;
    for (i = 0; i < 256; i = i + 1) {
        s = s + (int)buf[i];
    }
    printf("%d\n", s);
    return 0;
}

// CHECK-LABEL: # main
// The broadcast: one byte into eight through the multiply, then into sixteen.
// CHECK: movabs {{[a-z0-9]+}},0x101010101010101
// CHECK: imul   {{[a-z0-9]+}},{{[a-z0-9]+}}
// CHECK: movq   xmm{{[0-9]+}},{{[a-z0-9]+}}
// CHECK: punpcklqdq xmm{{[0-9]+}},xmm{{[0-9]+}}
// CHECK: movdqu XMMWORD PTR [{{.*}}],xmm{{[0-9]+}}
