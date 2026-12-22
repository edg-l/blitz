// Loops over arrays of records, done a vector at a time. Accesses to one base
// at one stride whose offsets fit inside the stride are fields of one record:
// four records are read as four whole vectors and split into one vector per
// field by even and odd lane picks (`shufps`), and written back the same way
// when every field is stored (`punpckldq`/`punpckhdq`), or one lane at a time
// when only some are. `pairs` steps two 64-bit fields (`punpcklqdq`). `gapped`
// reads two of four fields, so its vectors read the record after the last
// iteration's: that iteration is left to the scalar loop. `blocked` stores
// between two loads of one record, which reading the record whole at the
// first load would reorder: it stays scalar.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # fill
// CHECK: punpckhdq
// CHECK-LABEL: # update
// CHECK: shufps
// CHECK-LABEL: # pairs
// CHECK: punpcklqdq
// CHECK-LABEL: # gapped
// CHECK: shufps
// CHECK-LABEL: # blocked
// CHECK-NOT: shufps
// CHECK-LABEL: # main
// OUTPUT: 321280 43848
// OUTPUT: 43500906
// OUTPUT: 6968
// OUTPUT: 19
// EXIT: 0

extern int printf(char* fmt, ...);

struct Rec {
    int a;
    int b;
    int c;
    int total;
};

struct Pair {
    long lo;
    long hi;
};

__attribute__((noinline)) void fill(struct Rec* r, int seed) {
    for (int i = 0; i < 63; i = i + 1) {
        r[i].a = i * 3 + seed;
        r[i].b = i ^ seed;
        r[i].c = i + 7;
        r[i].total = 0;
    }
}

__attribute__((noinline)) void update(struct Rec* r) {
    for (int i = 0; i < 63; i = i + 1) {
        r[i].total = r[i].a + r[i].b * 2 - r[i].c;
    }
}

__attribute__((noinline)) long pairs(struct Pair* p) {
    long s = 0;
    for (int i = 0; i < 30; i = i + 1) {
        s = s + (p[i].lo ^ p[i].hi);
    }
    return s;
}

__attribute__((noinline)) int gapped(struct Rec* r) {
    int s = 0;
    for (int i = 0; i < 63; i = i + 1) {
        s = s + r[i].a - r[i].b;
    }
    return s;
}

__attribute__((noinline)) int blocked(struct Rec* r) {
    int s = 0;
    for (int i = 0; i < 63; i = i + 1) {
        int a = r[i].a;
        r[i].c = a + 1;
        s = s + r[i].b + a;
    }
    return s;
}

int main(int argc, char** argv) {
    struct Rec recs[63];
    struct Pair ps[30];
    fill(recs, argc);
    update(recs);
    int t = 0;
    int u = 0;
    for (int i = 0; i < 63; i = i + 1) {
        t = t + recs[i].total * (i + 1);
        u = u + recs[i].a * 7 + recs[i].c;
    }
    printf("%d %d\n", t, u);
    for (int i = 0; i < 30; i = i + 1) {
        ps[i].lo = (long)i * 100003 + argc;
        ps[i].hi = (long)i * 77 + 5;
    }
    printf("%ld\n", pairs(ps));
    printf("%d\n", gapped(recs) + 3000);
    printf("%d\n", blocked(recs) % 97);
    return 0;
}
