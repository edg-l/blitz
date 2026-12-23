// Stores under a branch. Where both arms store to one place, the store moves to the
// join and the arms only choose its value. Where one arm does, the vector loop stores in
// every lane, putting back what was there, if nobody else can see the array.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 794584
// OUTPUT: 1025683
// OUTPUT: 794584
// OUTPUT: 705348
// OUTPUT: 570939
// OUTPUT: 2457
// OUTPUT: 4020
// OUTPUT: 5613
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # both
// CHECK: pcmpgtd
// CHECK: movdqu
// CHECK: ret
__attribute__((noinline)) void both(int* to, int* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        if (from[i] > 40) {
            to[i] = 40;
        } else {
            to[i] = from[i];
        }
    }
}

// The inner join's store moves on to the outer one.
// CHECK-LABEL: # chain
// CHECK: pcmpgtd
// CHECK: pcmpgtd
// CHECK: ret
__attribute__((noinline)) void chain(int* to, int* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        if (from[i] > 40) {
            to[i] = 40;
        } else if (from[i] < 10) {
            to[i] = 10;
        } else {
            to[i] = from[i];
        }
    }
}

// Every round stores to the element first, so the second store adds no write.
// CHECK-LABEL: # after_store
// CHECK: pcmpgtd
// CHECK: ret
__attribute__((noinline)) void after_store(int* to, int* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        int v = from[i];
        to[i] = v;
        if (v > 40) {
            to[i] = 40;
        }
    }
}

// The caller's memory may be read-only where the branch is not taken.
// CHECK-LABEL: # one_arm
// CHECK-NOT: pcmpgtd
// CHECK: ret
__attribute__((noinline)) void one_arm(int* to, int* from, int n) {
    for (int i = 0; i < n; i = i + 1) {
        if (from[i] > to[i]) {
            to[i] = from[i];
        }
    }
}

// A local array no other code has the address of.
// CHECK-LABEL: # local
// CHECK: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int local(int* from, int n) {
    int best[64];
    for (int i = 0; i < 64; i = i + 1) {
        best[i] = i * 3 & 63;
    }
    for (int i = 0; i < 64; i = i + 1) {
        int v = from[i];
        if (v > best[i]) {
            best[i] = v - 1;
        }
    }
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        sum = sum * 3 + best[i] & 1048575;
    }
    return sum;
}

// Handing out one array says nothing about the array beside it.
// CHECK-LABEL: # beside_shared
// CHECK: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int beside_shared(int* from) {
    int shared[64];
    int best[64];
    after_store(shared, from, 64);
    for (int i = 0; i < 64; i = i + 1) {
        best[i] = 20;
    }
    for (int i = 0; i < 64; i = i + 1) {
        if (shared[i] > best[i]) {
            best[i] = shared[i];
        }
    }
    return best[5] * 100 + best[9];
}

// An array handed out may be read by whoever has it.
// CHECK-LABEL: # shared
// CHECK-NOT: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int shared(int* from) {
    int best[64];
    after_store(best, from, 64);
    for (int i = 0; i < 64; i = i + 1) {
        if (from[i] > best[i]) {
            best[i] = from[i] - 1;
        }
    }
    return best[5] * 100 + best[9];
}

// The second store to the element is spelled another way, and what the round read
// before it is out of date.
// CHECK-LABEL: # respelled
// CHECK-NOT: pcmpgtd
// CHECK: ret
__attribute__((noinline)) int respelled(int* from, int n) {
    int b[64];
    for (int i = 0; i < 64; i = i + 1) {
        b[i] = i;
    }
    int sum = 0;
    for (int i = 0; i < n; i = i + 1) {
        sum = sum + b[i];
        b[i + 2 - 2] = from[i];
        if (from[i] > 20) {
            b[i] = 7;
        }
        sum = sum + b[i];
    }
    return sum;
}

int check(int* a) {
    int sum = 0;
    for (int i = 0; i < 64; i = i + 1) {
        sum = sum * 3 + a[i] & 1048575;
    }
    return sum;
}

int main() {
    int from[64];
    int to[64];
    for (int i = 0; i < 64; i = i + 1) {
        from[i] = i * 37 & 63;
        to[i] = i;
    }
    both(to, from, 63);
    printf("%d\n", check(to));
    chain(to, from, 62);
    printf("%d\n", check(to));
    after_store(to, from, 61);
    printf("%d\n", check(to));
    one_arm(to, from, 64);
    printf("%d\n", check(to));
    printf("%d\n", local(from, 64));
    printf("%d\n", respelled(from, 63));
    printf("%d\n", beside_shared(from));
    printf("%d\n", shared(from));
    return 0;
}
