// Arrays of pointers, global structs and pointer-integer round trips.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
struct Pt { int x; int y; };
struct Pt gpts[3];
int* gptr;
int gvals[5];
int sum_pts(struct Pt* p, int n) { int s = 0; for (int i = 0; i < n; i++) { s += p[i].x * p[i].y; } return s; }
void fill(int* out, int n, int base) { for (int i = 0; i < n; i++) { out[i] = base + i; } }
int main(int argc, char** argv) {
    int a = 1;
    int b = 2;
    int c = 3;
    int* ptrs[3];
    ptrs[0] = &a; ptrs[1] = &b; ptrs[2] = &c;
    *ptrs[1] = 20;
    int t = 0;
    for (int i = 0; i < 3; i++) { t += *ptrs[i]; }
    printf("%d %d\n", t, b);
    for (int i = 0; i < 3; i++) { gpts[i].x = i + 1; gpts[i].y = i + 2; }
    printf("%d\n", sum_pts(gpts, 3));
    fill(gvals, 5, 100);
    gptr = &gvals[2];
    printf("%d %d %d\n", *gptr, gptr[-1], gptr[2]);
    struct Pt local[2];
    local[0] = gpts[2];
    local[1] = local[0];
    local[1].x = 99;
    printf("%d %d %d\n", local[0].x, local[1].x, local[1].y);
    char* words[3];
    words[0] = "alpha"; words[1] = "beta"; words[2] = "gamma";
    printf("%s %c %c\n", words[1], words[2][0], *(words[0] + 4));
    long diff = &gvals[4] - &gvals[1];
    printf("%ld\n", diff);
    int* np = 0;
    printf("%d %d\n", !np, np == 0);
    long addr = (long)&gvals[1];
    int* back = (int*)addr;
    printf("%d\n", *back);
    return 0;
}

// OUTPUT: 24 20
// OUTPUT: 20
// OUTPUT: 102 101 104
// OUTPUT: 3 99 4
// OUTPUT: beta g a
// OUTPUT: 3
// OUTPUT: 1 1
// OUTPUT: 101
// EXIT: 0
