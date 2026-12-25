// A parameter that arrives in a register keeps it until it is stored, and no longer.
//
// Six parameters arrive in registers here and more than ten are loaded from the stack behind
// them. Each of the six took part in every one of those loads in the interference graph, stored
// already or not, which made more values than there are registers, and `callee` did not compile
// at `-O1`.
//
// EXIT: 0
// OUTPUT: 24
// OUTPUT: 0

extern int printf(char* fmt, ...);
struct tiny { char a, b, c; };
struct both { long a; double b; };
struct doubles { double a, b; };
struct five { int a[5]; };
struct floats { float a, b, c; };
struct packed { float a; int b; };
struct big { long a, b; double c; };
struct swapped { double a; char b; };
struct one { float a; };
struct ints { int a, b, c; };
struct shared { union { double a; int b; }; };
struct bits { int a : 9, b : 11; unsigned c : 12; double d; };
struct word { short a; char b[5]; };
struct unaligned { char a; int b; short c; } __attribute__((packed));
struct trimmed { long a; int b; } __attribute__((packed));
struct alone { __int128 a; };
struct beside { char a; __int128 b; };
struct nested { struct packed a; struct one b[2]; };

__attribute__((noinline)) struct alone callee(int* wrong, struct trimmed p0, struct big p1, int p2, __int128 p3, struct alone p4, double p5, struct beside p6, int p7, __int128 p8, struct trimmed p9, struct big p10, int p11, __int128 p12, struct alone p13, double p14, struct beside p15, int p16, __int128 p17, struct trimmed p18, struct big p19, int p20, __int128 p21, struct alone p22, double p23) {
    struct alone result;
    result.a = 26;
    printf("%d\n", 24);
    if (p0.a != 1 || p0.b != 2) { *wrong = 1; return result; }
    p0.a = 0;
    p0.b = 0;
    if (p1.a != 6 || p1.b != 7 || p1.c != 8) { *wrong = 2; return result; }
    p1.a = 0;
    p1.b = 0;
    p1.c = 0;
    if (p2 != 1014) { *wrong = 3; return result; }
    if (p3 != ((__int128)109 << 64 | 1021)) { *wrong = 4; return result; }
    if (p4.a != 21) { *wrong = 5; return result; }
    p4.a = 0;
    if (p5 != -115.0) { *wrong = 6; return result; }
    if (p6.a != 31 || p6.b != 32) { *wrong = 7; return result; }
    p6.a = 0;
    p6.b = 0;
    if (p7 != 1049) { *wrong = 8; return result; }
    if (p8 != ((__int128)124 << 64 | 1056)) { *wrong = 9; return result; }
    if (p9.a != 46 || p9.b != 47) { *wrong = 10; return result; }
    p9.a = 0;
    p9.b = 0;
    if (p10.a != 51 || p10.b != 52 || p10.c != 53) { *wrong = 11; return result; }
    p10.a = 0;
    p10.b = 0;
    p10.c = 0;
    if (p11 != 1077) { *wrong = 12; return result; }
    if (p12 != ((__int128)136 << 64 | 1084)) { *wrong = 13; return result; }
    if (p13.a != 66) { *wrong = 14; return result; }
    p13.a = 0;
    if (p14 != 142.0) { *wrong = 15; return result; }
    if (p15.a != 76 || p15.b != 77) { *wrong = 16; return result; }
    p15.a = 0;
    p15.b = 0;
    if (p16 != 1112) { *wrong = 17; return result; }
    if (p17 != ((__int128)151 << 64 | 1119)) { *wrong = 18; return result; }
    if (p18.a != 91 || p18.b != 92) { *wrong = 19; return result; }
    p18.a = 0;
    p18.b = 0;
    if (p19.a != 96 || p19.b != 97 || p19.c != 98) { *wrong = 20; return result; }
    p19.a = 0;
    p19.b = 0;
    p19.c = 0;
    if (p20 != 1140) { *wrong = 21; return result; }
    if (p21 != ((__int128)163 << 64 | 1147)) { *wrong = 22; return result; }
    if (p22.a != 111) { *wrong = 23; return result; }
    p22.a = 0;
    if (p23 != -169.0) { *wrong = 24; return result; }
    return result;
}

extern int printf(char* fmt, ...);
int probe_lost;
__attribute__((noinline)) struct alone callee(int* wrong, struct trimmed p0, struct big p1, int p2, __int128 p3, struct alone p4, double p5, struct beside p6, int p7, __int128 p8, struct trimmed p9, struct big p10, int p11, __int128 p12, struct alone p13, double p14, struct beside p15, int p16, __int128 p17, struct trimmed p18, struct big p19, int p20, __int128 p21, struct alone p22, double p23);

__attribute__((noinline)) int hold(int a0, int a1, int a2, int a3, int a4, int a5, double x0, double x1, double x2, double x3, double x4, double x5, double x6, double x7) {
    struct trimmed v0;
    v0.a = 1;
    v0.b = 2;
    struct big v1;
    v1.a = 6;
    v1.b = 7;
    v1.c = 8;
    int v2 = 1014;
    __int128 v3 = ((__int128)109 << 64 | 1021);
    struct alone v4;
    v4.a = 21;
    double v5 = -115.0;
    struct beside v6;
    v6.a = 31;
    v6.b = 32;
    int v7 = 1049;
    __int128 v8 = ((__int128)124 << 64 | 1056);
    struct trimmed v9;
    v9.a = 46;
    v9.b = 47;
    struct big v10;
    v10.a = 51;
    v10.b = 52;
    v10.c = 53;
    int v11 = 1077;
    __int128 v12 = ((__int128)136 << 64 | 1084);
    struct alone v13;
    v13.a = 66;
    double v14 = 142.0;
    struct beside v15;
    v15.a = 76;
    v15.b = 77;
    int v16 = 1112;
    __int128 v17 = ((__int128)151 << 64 | 1119);
    struct trimmed v18;
    v18.a = 91;
    v18.b = 92;
    struct big v19;
    v19.a = 96;
    v19.b = 97;
    v19.c = 98;
    int v20 = 1140;
    __int128 v21 = ((__int128)163 << 64 | 1147);
    struct alone v22;
    v22.a = 111;
    double v23 = -169.0;
    int wrong = 0;
    struct alone r = callee(&wrong, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23);
    if (probe_lost != 0) { return probe_lost; }
    if (wrong != 0) { return wrong; }
    if (r.a != 26) { return 400; }
    if (v0.a != 1 || v0.b != 2) { return 500; }
    if (v1.a != 6 || v1.b != 7 || v1.c != 8) { return 501; }
    if (v2 != 1014) { return 502; }
    if (v3 != ((__int128)109 << 64 | 1021)) { return 503; }
    if (v4.a != 21) { return 504; }
    if (v5 != -115.0) { return 505; }
    if (v6.a != 31 || v6.b != 32) { return 506; }
    if (v7 != 1049) { return 507; }
    if (v8 != ((__int128)124 << 64 | 1056)) { return 508; }
    if (v9.a != 46 || v9.b != 47) { return 509; }
    if (v10.a != 51 || v10.b != 52 || v10.c != 53) { return 510; }
    if (v11 != 1077) { return 511; }
    if (v12 != ((__int128)136 << 64 | 1084)) { return 512; }
    if (v13.a != 66) { return 513; }
    if (v14 != 142.0) { return 514; }
    if (v15.a != 76 || v15.b != 77) { return 515; }
    if (v16 != 1112) { return 516; }
    if (v17 != ((__int128)151 << 64 | 1119)) { return 517; }
    if (v18.a != 91 || v18.b != 92) { return 518; }
    if (v19.a != 96 || v19.b != 97 || v19.c != 98) { return 519; }
    if (v20 != 1140) { return 520; }
    if (v21 != ((__int128)163 << 64 | 1147)) { return 521; }
    if (v22.a != 111) { return 522; }
    if (v23 != -169.0) { return 523; }
    if (a0 != 31) { return 100; }
    if (a1 != 32) { return 101; }
    if (a2 != 33) { return 102; }
    if (a3 != 34) { return 103; }
    if (a4 != 35) { return 104; }
    if (a5 != 36) { return 105; }
    if (x0 != 51.5) { return 200; }
    if (x1 != 52.5) { return 201; }
    if (x2 != 53.5) { return 202; }
    if (x3 != 54.5) { return 203; }
    if (x4 != 55.5) { return 204; }
    if (x5 != 56.5) { return 205; }
    if (x6 != 57.5) { return 206; }
    if (x7 != 58.5) { return 207; }
    return 0;
}

int main() {
    int r = hold(31, 32, 33, 34, 35, 36, 51.5, 52.5, 53.5, 54.5, 55.5, 56.5, 57.5, 58.5);
    printf("%d\n", r);
    return 0;
}
