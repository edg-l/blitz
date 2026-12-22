// Loop strength reduction moving a loop's exit test onto a pointer, and one
// pointer serving the fields of a record.
//
// `recs[i].a` to `recs[i].total` are one address plus 0, 4, 8 and 12, so the
// loop steps one pointer by 16 and reaches the fields by displacement. The
// index feeds nothing but those addresses and its own test, so the test
// compares the pointer against the address at the bound instead, and the
// index is not carried at all. Each loop exercises one mapping of the index's
// order onto the pointer's: `<` ascending, `>=` descending (both step
// downward, so the order is kept), `<=`, `!=`, and a loop that runs zero
// times at one argc and once at another. The bounds come from argc so no
// trip count is known.

// Nothing here compares unsigned values, so an unsigned branch is a test on
// a pointer.
// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # main
// CHECK: DWORD PTR [{{r[a-z0-9]+}}+0xc]
// CHECK: {{j(b|ae|be|a) }}
// OUTPUT: 31120
// OUTPUT: 3715
// OUTPUT: 3087
// OUTPUT: 2217
// OUTPUT: 0
// EXIT: 0

extern int printf(char* fmt, ...);

struct Rec {
    int a;
    int b;
    int c;
    int total;
};

int main(int argc, char** argv) {
    struct Rec recs[64];
    int n = 60 + argc;
    for (int i = 0; i < n; i = i + 1) {
        recs[i].a = i * 3 + argc;
        recs[i].b = i ^ 5;
        recs[i].c = i & 7;
        recs[i].total = 0;
    }

    for (int i = 0; i < n; i = i + 1) {
        recs[i].total = recs[i].total + recs[i].a + recs[i].b + recs[i].c;
    }
    int s0 = 0;
    for (int i = 0; i < n; i = i + 1) {
        s0 = s0 + recs[i].total * (i + 1);
    }
    printf("%d\n", s0 / 10);

    int s1 = 0;
    for (int i = n - 1; i >= 3; i = i - 1) {
        recs[i].c = recs[i].a - recs[i].b;
    }
    for (int i = 0; i < n; i = i + 1) {
        s1 = s1 + recs[i].c;
    }
    printf("%d\n", s1);

    for (int i = 0; i <= n - 2; i = i + 1) {
        recs[i].b = recs[i].a + 1;
    }
    int s2 = 0;
    for (int i = 0; i < n; i = i + 1) {
        s2 = s2 + recs[i].b;
    }
    printf("%d\n", s2 - 2400);

    for (int i = 0; i != n; i = i + 1) {
        recs[i].a = recs[i].c & 31;
    }
    int s3 = 0;
    for (int i = 0; i < n; i = i + 1) {
        s3 = s3 + recs[i].a * 3;
    }
    printf("%d\n", s3);

    int s4 = 0;
    for (int i = 5; i < argc + 3; i = i + 1) {
        recs[i].total = 7;
    }
    for (int i = 5; i < 8; i = i + 1) {
        s4 = s4 + (recs[i].total == 7);
    }
    printf("%d\n", s4);
    return 0;
}
