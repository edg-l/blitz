// A linked list through an array of structs, and pointer walks.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
struct Node { int val; struct Node* next; };
int main() {
    struct Node n[4];
    for (int i = 0; i < 4; i++) { n[i].val = i * 3; n[i].next = 0; }
    for (int i = 0; i < 3; i++) { n[i].next = &n[i + 1]; }
    int s = 0;
    struct Node* p = &n[0];
    while (p) { s += p->val; p = p->next; }
    printf("%d\n", s);
    printf("%d\n", n[0].next->next->val);
    int vals[5];
    int* vp = vals;
    for (int i = 0; i < 5; i++) { *vp = i; vp++; }
    printf("%d\n", vals[4]);
    int* end = vals + 5;
    int cnt = 0;
    for (int* q = vals; q < end; q++) { cnt += *q; }
    printf("%d\n", cnt);
    char str[6];
    char* w = str;
    *w++ = 'h'; *w++ = 'i'; *w = 0;
    printf("%s\n", str);
    return 0;
}

// OUTPUT: 18
// OUTPUT: 6
// OUTPUT: 4
// OUTPUT: 10
// OUTPUT: hi
// EXIT: 0
