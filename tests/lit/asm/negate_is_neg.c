// `-x` is `neg`, which needs no register holding the zero that `0 - x` would
// subtract from.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: -6 6

extern int printf(char* fmt, ...);

__attribute__((noinline)) int flip(int x) { return -x; }

__attribute__((noinline)) long flip64(long x) { return 0 - x; }

int main(int argc, char** argv) {
    printf("%d %d\n", flip(argc + 5), (int)flip64(-(argc + 5)));
    return 0;
}

// CHECK-LABEL: # flip
// CHECK: neg
// CHECK-NOT: sub
// CHECK-LABEL: # flip64
// CHECK: neg
// CHECK-NOT: sub
// CHECK-LABEL: # main
