// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// 64-bit integers beside 32-bit ones are done four rounds at a time, a pair of vectors each.

// OUTPUT: 0 0 0
// OUTPUT: 0 0 16243676
// OUTPUT: 0 0 16243676
// OUTPUT: 0 0 16243676
// OUTPUT: 726138482431119713 0 225868
// OUTPUT: -4064459819914937424 0 16243676
// OUTPUT: -4064459819914937424 -6410180061164198947 16243676
// OUTPUT: 3773791432800000863 -6410180061164198947 10436410
// OUTPUT: 5724862128154273632 -6410180061164198947 16266931
// OUTPUT: -8756053654078689943 -6410180061164198947 16243676
// OUTPUT: -8756053654078689943 2012832141154895177 16243676
// OUTPUT: 1183020673414302212 2012832141154895177 13399537
// OUTPUT: -1059857424175313407 2012832141154895177 13899717
// OUTPUT: 1401629137681027847 2012832141154895177 16243676
// OUTPUT: 1401629137681027847 -1078211882339230892 16243676
// OUTPUT: 3190713040531567707 -1078211882339230892 2184597
// OUTPUT: -1059858305496021312 -1078211882339230892 15277098
// OUTPUT: -2473246907605099182 -1078211882339230892 16243676
// OUTPUT: -2473246907605099182 -9163895814784882414 16243676
// OUTPUT: -4894984141101905400 -9163895814784882414 7332070
// EXIT: 0

extern int printf(char* fmt, ...);

// CHECK-LABEL: # clear
// CHECK: movdqu XMMWORD PTR
// CHECK: movdqu XMMWORD PTR
// CHECK: movdqu XMMWORD PTR
__attribute__((noinline)) void clear(long* keys, int* values, int n) {
    for (int i = 0; i < n; i = i + 1) {
        keys[i] = -1;
        values[i] = 3;
    }
}

// CHECK-LABEL: # widen
// CHECK: psrad
// CHECK: punpckldq
// CHECK: punpckhdq
__attribute__((noinline)) void widen(long* out, int* in, long add, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (long)in[i] + add;
    }
}

// CHECK-LABEL: # widen_unsigned
// CHECK-NOT: psrad
// CHECK: punpckldq
__attribute__((noinline)) void widen_unsigned(unsigned long* out, unsigned int* in, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (unsigned long)in[i] ^ 5000000000;
    }
}

// CHECK-LABEL: # narrow
// CHECK: shufps
__attribute__((noinline)) void narrow(int* out, long* in, long* copy, int n) {
    for (int i = 0; i < n; i = i + 1) {
        out[i] = (int)in[i] + i;
        copy[i] = in[i] - (long)i;
    }
}

long wide[24];
long other[24];
int small[24];

__attribute__((noinline)) void show() {
    long a = 0;
    long b = 0;
    int c = 0;
    for (int i = 0; i < 24; i = i + 1) {
        a = a * 31 + wide[i];
        b = b * 31 + other[i];
        c = (c * 7 + small[i]) & 16777215;
    }
    printf("%ld %ld %d\n", a, b, c);
}

int main() {
    for (int n = 0; n < 24; n = n + 5) {
        clear(wide, small, n);
        show();
        for (int i = 0; i < 24; i = i + 1) {
            small[i] = (i - 11) * 123456789;
        }
        widen(wide, small, 77, n);
        show();
        widen_unsigned((unsigned long*)other, (unsigned int*)small, n);
        show();
        narrow(small, other, wide, n);
        show();
    }
    return 0;
}
