// A `switch` with many cases goes through a table: whatever its type, where its values start,
// how many are missing among them, and what falls into what.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// OUTPUT: -1 -1 11 7 5 3 19 2 23 -1 13 -1 -1 103 103 15 3 111 103 3 2 103 12 6 103 70 103 103 
// OUTPUT: 9 2 8 3 7 4 0 5 0 0 0 7 0 8 0 9 69 10 0 0 67 0 66 0 65 0 0 0 1 50 0
// OUTPUT: 0 0 6 5 4 3 1 2 8 9 0 0 7 0
// OUTPUT: 1 0 2 3 0 4 5 6 0 11 26 0 8 9 228 1236
//
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # dense
// CHECK: jmp    QWORD PTR [r11+{{[a-z0-9]+}}*8]
__attribute__((noinline)) int dense(int x) {
    switch (x) {
        case 0: return 11;
        case 1: return 7;
        case 2: return 5;
        case 3: return 3;
        case 4: return 19;
        case 5: return 2;
        case 6: return 23;
        case 8: return 13;
        default: return -1;
    }
}

__attribute__((noinline)) int negative(int x) {
    int r = 1;
    switch (x) {
        case -3: r += 4;
        case -2: r *= 3; break;
        case -1: r = 9;
        default: r += 100;
        case 1: r += 2; break;
        case 2: r = x; break;
        case 4: r = 8;
        case 5: r += x; break;
        case 7: r = 70; break;
    }
    return r;
}

__attribute__((noinline)) long wide(long x) {
    switch (x) {
        case -9223372036854775807L - 1: return 1;
        case -9223372036854775807L: return 2;
        case -9223372036854775807L + 1: return 3;
        case -9223372036854775807L + 2: return 4;
        case -9223372036854775807L + 3: return 5;
        case -9223372036854775807L + 5: return 7;
        case -9223372036854775807L + 6: return 8;
        case -9223372036854775807L + 7: return 9;
        case -9223372036854775807L + 8: return 10;
        case 5: return 50;
        case 9223372036854775795L: return 65;
        case 9223372036854775796L: return 66;
        case 9223372036854775797L: return 67;
        case 9223372036854775799L: return 69;
        case 9223372036854775805L: return 7;
        case 9223372036854775806L: return 8;
        case 9223372036854775807L: return 9;
    }
    return 0;
}

__attribute__((noinline)) int unsigned_top(unsigned x) {
    switch (x) {
        case 0u: return 1;
        case 1u: return 2;
        case 2u: return 8;
        case 3u: return 9;
        case 4294967295u: return 3;
        case 4294967294u: return 4;
        case 4294967293u: return 5;
        case 4294967292u: return 6;
        case 2147483648u: return 7;
    }
    return 0;
}

__attribute__((noinline)) int scattered(int x) {
    switch (x) {
        case 1: return 1;
        case 10: return 2;
        case 100: return 3;
        case 1000: return 4;
        case 1001: return 5;
        case 1002: return 6;
        case 1005: return 11;
        case 1006: return 12;
        case 1009: return 15;
        case 1012: return 18;
        case 1020: return 26;
        case 100000: return 8;
        case 1000000: return 9;
    }
    return 0;
}

// A small machine: the switch decides the state that the next round switches on.
__attribute__((noinline)) int machine(char* s) {
    int state = 0, seen = 0;
    for (int i = 0; s[i] != 0; i++) {
        switch (state) {
            case 0: state = s[i] == 'a' ? 1 : 4; break;
            case 1: state = s[i] == 'b' ? 2 : 0; seen += i; break;
            case 2: seen = seen * 3; state = 3; break;
            case 3: state = 0; seen++; continue;
            case 4: state = seen & 7; break;
            case 5: state = 7; break;
            case 6: seen -= 5; state = 2; break;
            case 7: state = 1; seen += 2;
        }
        seen ^= state << 4;
    }
    return seen;
}

int main(void) {
    for (int i = -2; i < 11; i++) printf("%d ", dense(i));
    for (int i = -5; i < 10; i++) printf("%d ", negative(i));
    printf("\n");
    for (long i = 0; i < 14; i++) {
        printf("%ld %ld ", wide(9223372036854775807L - i), wide(-9223372036854775807L + i));
    }
    printf("%ld %ld %ld\n", wide(-9223372036854775807L - 1), wide(5), wide(0));
    for (unsigned i = 4294967290u; i != 6u; i++) printf("%d ", unsigned_top(i));
    printf("%d %d\n", unsigned_top(2147483648u), unsigned_top(2147483647u));
    int at[14] = {1, 2, 10, 100, 999, 1000, 1001, 1002, 1003, 1005, 1020, 1021, 100000, 1000000};
    for (int i = 0; i < 14; i++) printf("%d ", scattered(at[i]));
    printf("%d %d\n", machine("abxabcaabbbaxab"), machine("zzabababzzzzab"));
    return 0;
}
