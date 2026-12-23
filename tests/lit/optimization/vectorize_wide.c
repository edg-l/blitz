// A loop of a length only the running program knows does four vectors a round, then the
// loop of one vector what that leaves over, then the scalar loop the rest.
//
// `largest` finds the largest of the four before it looks at the total. `fill` stores
// alone. Every length from 0 to 40 is run, so each loop ends in every way it can, and the
// elements past the end are checked to be untouched.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # largest
// CHECK: pcmpgtd
// CHECK: pcmpgtd
// CHECK: pcmpgtd
// CHECK: pcmpgtd
// CHECK: add    {{[a-z0-9]+}},0x10
// CHECK: add    {{[a-z0-9]+}},0x4
// CHECK-LABEL: # fill
// CHECK: movdqu XMMWORD PTR
// CHECK: movdqu XMMWORD PTR
// CHECK: movdqu XMMWORD PTR
// CHECK: movdqu XMMWORD PTR
// CHECK: add    {{[a-z0-9]+}},0x10
// CHECK: add    {{[a-z0-9]+}},0x4

extern int printf(char* fmt, ...);

__attribute__((noinline)) int largest(int* v, int n) {
    int best = -1000000;
    for (int i = 0; i < n; i = i + 1) {
        best = v[i] > best ? v[i] : best;
    }
    return best;
}
__attribute__((noinline)) void fill(int* v, int n, int x) {
    for (int i = 0; i < n; i = i + 1) {
        v[i] = x;
    }
}
int main(int argc, char** argv) {
    int v[48];
    int bad = 0;
    int sum = 0;
    for (int n = 0; n <= 40; n = n + 1) {
        for (int at = 0; at < n; at = at + 1) {
            for (int i = 0; i < 48; i = i + 1) {
                v[i] = i < n ? -i - 5 : 999;
            }
            v[at] = at + argc;
            int got = largest(v, n);
            if (got != at + argc) {
                bad = bad + 1;
            }
            sum = sum + got;
        }
        for (int i = 0; i < 48; i = i + 1) {
            v[i] = i;
        }
        fill(v, n, -7);
        for (int i = 0; i < 48; i = i + 1) {
            int want = i < n ? -7 : i;
            if (v[i] != want) {
                bad = bad + 1;
            }
        }
    }
    printf("%d %d\n", bad, sum);
    return 0;
}
