// RUN: %tinyc %s --emit-asm 2>&1 | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// OUTPUT: 73e88fa2dba234c7
// EXIT: 0
// A helper smaller than the call to it is inlined at each of 160 calls.

int printf(char *f, ...);

static unsigned long mix(unsigned long x, unsigned long n) { return ((x >> n) ^ (x << (64 - n))) + n; }

// CHECK-LABEL: # rounds
// CHECK-NOT: call
// CHECK: ret
__attribute__((noinline)) unsigned long rounds(unsigned long x) {
    x = mix(x, 4); x = mix(x, 11); x = mix(x, 18); x = mix(x, 25); x = mix(x, 32); x = mix(x, 39); x = mix(x, 46); x = mix(x, 53);
    x = mix(x, 60); x = mix(x, 6); x = mix(x, 13); x = mix(x, 20); x = mix(x, 27); x = mix(x, 34); x = mix(x, 41); x = mix(x, 48);
    x = mix(x, 55); x = mix(x, 1); x = mix(x, 8); x = mix(x, 15); x = mix(x, 22); x = mix(x, 29); x = mix(x, 36); x = mix(x, 43);
    x = mix(x, 50); x = mix(x, 57); x = mix(x, 3); x = mix(x, 10); x = mix(x, 17); x = mix(x, 24); x = mix(x, 31); x = mix(x, 38);
    x = mix(x, 45); x = mix(x, 52); x = mix(x, 59); x = mix(x, 5); x = mix(x, 12); x = mix(x, 19); x = mix(x, 26); x = mix(x, 33);
    x = mix(x, 40); x = mix(x, 47); x = mix(x, 54); x = mix(x, 61); x = mix(x, 7); x = mix(x, 14); x = mix(x, 21); x = mix(x, 28);
    x = mix(x, 35); x = mix(x, 42); x = mix(x, 49); x = mix(x, 56); x = mix(x, 2); x = mix(x, 9); x = mix(x, 16); x = mix(x, 23);
    x = mix(x, 30); x = mix(x, 37); x = mix(x, 44); x = mix(x, 51); x = mix(x, 58); x = mix(x, 4); x = mix(x, 11); x = mix(x, 18);
    x = mix(x, 25); x = mix(x, 32); x = mix(x, 39); x = mix(x, 46); x = mix(x, 53); x = mix(x, 60); x = mix(x, 6); x = mix(x, 13);
    x = mix(x, 20); x = mix(x, 27); x = mix(x, 34); x = mix(x, 41); x = mix(x, 48); x = mix(x, 55); x = mix(x, 1); x = mix(x, 8);
    x = mix(x, 15); x = mix(x, 22); x = mix(x, 29); x = mix(x, 36); x = mix(x, 43); x = mix(x, 50); x = mix(x, 57); x = mix(x, 3);
    x = mix(x, 10); x = mix(x, 17); x = mix(x, 24); x = mix(x, 31); x = mix(x, 38); x = mix(x, 45); x = mix(x, 52); x = mix(x, 59);
    x = mix(x, 5); x = mix(x, 12); x = mix(x, 19); x = mix(x, 26); x = mix(x, 33); x = mix(x, 40); x = mix(x, 47); x = mix(x, 54);
    x = mix(x, 61); x = mix(x, 7); x = mix(x, 14); x = mix(x, 21); x = mix(x, 28); x = mix(x, 35); x = mix(x, 42); x = mix(x, 49);
    x = mix(x, 56); x = mix(x, 2); x = mix(x, 9); x = mix(x, 16); x = mix(x, 23); x = mix(x, 30); x = mix(x, 37); x = mix(x, 44);
    x = mix(x, 51); x = mix(x, 58); x = mix(x, 4); x = mix(x, 11); x = mix(x, 18); x = mix(x, 25); x = mix(x, 32); x = mix(x, 39);
    x = mix(x, 46); x = mix(x, 53); x = mix(x, 60); x = mix(x, 6); x = mix(x, 13); x = mix(x, 20); x = mix(x, 27); x = mix(x, 34);
    x = mix(x, 41); x = mix(x, 48); x = mix(x, 55); x = mix(x, 1); x = mix(x, 8); x = mix(x, 15); x = mix(x, 22); x = mix(x, 29);
    x = mix(x, 36); x = mix(x, 43); x = mix(x, 50); x = mix(x, 57); x = mix(x, 3); x = mix(x, 10); x = mix(x, 17); x = mix(x, 24);
    x = mix(x, 31); x = mix(x, 38); x = mix(x, 45); x = mix(x, 52); x = mix(x, 59); x = mix(x, 5); x = mix(x, 12); x = mix(x, 19);
    return x;
}

// CHECK-LABEL: # main

int main() {
    printf("%lx\n", rounds(0x8123456789abcdefUL));
    return 0;
}
