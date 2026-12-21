// A loop whose state only ever holds constants gets a copy of its body per
// state, so no iteration compares the state again. The counter, the
// accumulator and the store index cross between copies, and two of them are
// read after the loop.

// RUN: %tinyc %s --emit-ir 2>&1
// OUTPUT: 18 793
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: function run
// CHECK-NOT: x86_cmp_imm(1, I32)
// CHECK-NOT: x86_cmp_imm(2, I32)
// CHECK: ret
__attribute__((noinline))
int run(unsigned char* in, unsigned char* out, int n) {
    int state = 0;
    int kept = 0;
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        int c = (int)in[i];
        if (state == 0) {
            if (c & 4) { state = 1; } else { state = 2; }
        } else {
            if (state == 1) {
                if (c > 90) { state = 2; } else { state = 0; }
            } else {
                out[kept] = in[i];
                kept = kept + 1;
                sum = sum + c;
                state = 0;
            }
        }
    }
    return sum * 100 + kept;
}

int main(int argc, char** argv) {
    unsigned char in[64];
    unsigned char out[64];
    for (int i = 0; i < 64; i = i + 1) {
        in[i] = (unsigned char)((i * 37 + 11) & 127);
        out[i] = (unsigned char)0;
    }
    int r = run(in, out, 64);
    int check = 0;
    for (int i = 0; i < 64; i = i + 1) {
        check = check + (int)out[i];
    }
    printf("%d %d\n", r % 100, check);
    return 0;
}
