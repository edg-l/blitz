// The conditional operator's result has the type C17 6.5.15p5 gives it: the
// usual arithmetic conversion of two arithmetic operands, or the pointer type
// when either operand is a pointer.
//
// tinyc gave the result the then-arm's type and converted the else-arm to it,
// so `c ? 1 : 2.5` truncated 2.5 to 2, `c ? -1 : u` stayed a signed int, and
// `c ? 0 : 5000000000` wrapped to 705032704. Found by probing the C surface
// against cc.

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int a = argc + 2;
    unsigned u = 2;
    long r = a > 2 ? -1 : u;
    printf("%ld\n", r);
    double d = a > 5 ? 1 : 2.5;
    printf("%f\n", d);
    long w = a < 0 ? 0 : 5000000000;
    printf("%ld\n", w);
    char c = -3;
    unsigned char uc = 200;
    int ci = a > 0 ? c : uc;
    printf("%d\n", ci);
    float f = 1.5f;
    double g = a > 0 ? f : 0.25;
    printf("%f\n", g);
    printf("%d\n", -1 < (a > 0 ? u : 0) ? 1 : 0);
    int arr[3];
    arr[0] = 10;
    arr[1] = 20;
    arr[2] = 30;
    int* p = a > 100 ? 0 : arr + 1;
    printf("%d\n", *p);
    int* q = a > 0 ? arr + 2 : 0;
    printf("%d\n", *q);
    return 0;
}

// OUTPUT: 4294967295
// OUTPUT: 2.500000
// OUTPUT: 5000000000
// OUTPUT: -3
// OUTPUT: 1.500000
// OUTPUT: 0
// OUTPUT: 20
// OUTPUT: 30
// EXIT: 0
