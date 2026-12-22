// A unit-stride byte copy becomes a sixteen-byte one.
//
// The trip count is a multiple of sixteen, so the scalar loop is left testing
// 256 < 256 and runs nothing -- it stays in the emitted code because nothing
// here proves the tail empty, and the branch that skips it costs one test.
//
// `argc` seeds the data so no constant folding can evaluate the copy away.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 32640
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    unsigned char src[256];
    unsigned char dst[256];
    int i = 0;
    for (i = 0; i < 256; i = i + 1) {
        src[i] = (unsigned char)((i * 5 + argc - 1) & 255);
    }
    for (i = 0; i < 256; i = i + 1) {
        dst[i] = src[i];
    }
    int s = 0;
    for (i = 0; i < 256; i = i + 1) {
        s = s + (int)dst[i];
    }
    printf("%d\n", s);
    return 0;
}

// CHECK-LABEL: # main
// Sixteen bytes in and sixteen out, at the same index.
// CHECK: movdqu xmm{{[0-9]+}},XMMWORD PTR [{{.*}}]
// CHECK: movdqu XMMWORD PTR [{{.*}}],xmm{{[0-9]+}}
// The counter advances by whole vectors.
// CHECK: add    {{[a-z0-9]+}},0x{{[1-8]}}0
