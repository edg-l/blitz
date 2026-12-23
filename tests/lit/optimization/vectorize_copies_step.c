// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// Four vectors of records are updated a round. One pointer reaches all of them, stepping by
// the four together, and each lane goes from its vector register to its record.
//
// CHECK-LABEL: # add_up
// CHECK-NOT: shl
// CHECK: movss  DWORD PTR [{{[a-z0-9]+}}+0xfc],xmm
// CHECK-NOT: shl
// CHECK: 0x100
// CHECK-LABEL: # main
// OUTPUT: 200 239 895 2773 2514767072
// EXIT: 0

extern int printf(char* fmt, ...);

struct Rec {
    int a;
    int b;
    int c;
    int total;
};

__attribute__((noinline)) void add_up(struct Rec* recs) {
    for (int i = 0; i < 64; i = i + 1) {
        recs[i].total = recs[i].total + recs[i].a * 3 + recs[i].b - recs[i].c;
    }
}

int main(void) {
    struct Rec recs[64];
    for (int i = 0; i < 64; i = i + 1) {
        recs[i].a = i * 7;
        recs[i].b = 100 - i;
        recs[i].c = i & 5;
        recs[i].total = i;
    }
    add_up(recs);
    add_up(recs);
    unsigned int all = 0u;
    for (int i = 0; i < 64; i = i + 1) {
        all = all * 31u + (unsigned int)recs[i].total;
    }
    printf("%d %d %d %d %u\n", recs[0].total, recs[1].total, recs[17].total, recs[63].total, all);
    return 0;
}
