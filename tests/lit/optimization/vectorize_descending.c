// Loops counting down, done a vector at a time from the top: a copy, a value
// computed from the counter itself, and a sum. The ranges leave a scalar
// remainder at the bottom -- 97 bytes from 99 down to 3, 61 halves from 60
// down to 0 -- and the counter value fills lanes in memory order, so a vector
// covering elements `v-L+1..=v` is built from the induction vector, not from
// `v`.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # main
// CHECK: movdqu
// CHECK: paddw
// OUTPUT: 11098
// OUTPUT: 13749
// OUTPUT: 5088
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    unsigned char src[100];
    unsigned char dst[100];
    short halves[61];
    for (int i = 0; i < 100; i = i + 1) {
        src[i] = (unsigned char)(i * 3 + argc);
        dst[i] = (unsigned char)0;
    }
    for (int i = 99; i >= 3; i = i - 1) {
        dst[i] = src[i];
    }
    for (int i = 60; i >= 0; i = i - 1) {
        halves[i] = (short)(i * 7 - argc);
    }
    int total = 0;
    for (int i = 99; i >= 0; i = i - 1) {
        total = total + (int)dst[i];
    }
    int weighted = 0;
    for (int i = 0; i < 61; i = i + 1) {
        weighted = weighted + (int)halves[i];
    }
    int ints[50];
    for (int i = 0; i < 50; i = i + 1) {
        ints[i] = i + argc;
    }
    int back = 0;
    for (int i = 49; i >= 2; i = i - 1) {
        back = back + ints[i];
    }
    printf("%d\n", total);
    printf("%d\n", weighted + 1000);
    printf("%d\n", back * 4);
    return 0;
}
