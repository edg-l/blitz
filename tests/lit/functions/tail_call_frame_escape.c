// A call in tail position whose callee can reach the caller's locals stays a
// call: jumping would hand it a pointer into a frame that is already gone. The
// pointer may be an argument, one the next invocation of the same function
// overwrites, or one stored where the callee finds it. `forward` holds an array
// it lends to nobody, so its tail call is still a jump.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # by_argument
// CHECK: call
// CHECK-LABEL: # to_itself
// CHECK: call
// CHECK-LABEL: # through_memory
// CHECK: call
// CHECK-LABEL: # forward
// CHECK-NOT: call
// CHECK: jmp
// OUTPUT: 280 10 10055 200
// EXIT: 0

extern int printf(char* fmt, ...);

struct box {
    int* p;
    int n;
};

__attribute__((noinline)) int weigh(int* p, int n) {
    int t[8];
    for (int i = 0; i < 8; i = i + 1) {
        t[i] = n * 100 + i;
    }
    int s = 0;
    for (int i = 0; i < 8; i = i + 1) {
        s = s + p[i] * (i + 1) + (t[(i * n) & 7] & 1);
    }
    return s;
}

__attribute__((noinline)) int by_argument(int x) {
    int a[8];
    for (int i = 0; i < 8; i = i + 1) {
        a[i] = x + i;
    }
    return weigh(a, x);
}

__attribute__((noinline)) int to_itself(int* prev, int n) {
    int cur[4];
    for (int i = 0; i < 4; i = i + 1) {
        cur[i] = n + i;
    }
    int s = 0;
    for (int i = 0; i < 4; i = i + 1) {
        s = s + prev[i] * cur[3 - i];
    }
    if (n <= 0) {
        return s;
    }
    return to_itself(cur, n - 1 - (s & 1));
}

__attribute__((noinline)) int read_box(struct box* b) {
    int t[6];
    for (int i = 0; i < 6; i = i + 1) {
        t[i] = b->n + i * 50;
    }
    return b->p[2] * 1000 + t[b->n & 3];
}

__attribute__((noinline)) int through_memory(struct box* b, int x) {
    int a[4];
    for (int i = 0; i < 4; i = i + 1) {
        a[i] = x * i;
    }
    b->p = a;
    b->n = x;
    return read_box(b);
}

__attribute__((noinline)) int forward(int* p, int x) {
    int a[8];
    for (int i = 0; i < 8; i = i + 1) {
        a[i] = p[i] + x;
    }
    return weigh(p, a[x & 7] & 3);
}

int main(int argc, char** argv) {
    int one = argc / argc;
    int z[8];
    for (int i = 0; i < 8; i = i + 1) {
        z[i] = 7 - i / 4 * 2;
    }
    struct box b;
    int r0 = by_argument(one + 2);
    for (int i = 0; i < 4; i = i + 1) {
        z[i] = 7;
    }
    int r1 = to_itself(z, one + 4);
    int r2 = through_memory(&b, one + 4);
    printf("%d %d %d %d\n", r0, r1, r2, forward(z, one));
    return 0;
}
