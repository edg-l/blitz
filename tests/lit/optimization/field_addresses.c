// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// OUTPUT: 5 7 42
// A field that several blocks read and write is reached from the struct's own register in each.
// CHECK-LABEL: # take
// CHECK-NOT: lea {{.*}}[rdi+0x
// CHECK: cmp
// CHECK: ret
int printf(const char *, ...);

typedef struct { unsigned char *next; int state, left; int pad[4]; unsigned held; int live; } Reader;

__attribute__((noinline)) int take(Reader *s, int n) {
    s->state = 40;
    while (s->live < n) {
        if (s->left == 0) return -1;
        s->held = (s->held << 8) | *s->next;
        s->live += 8;
        s->next = s->next + 1;
        s->left--;
    }
    s->live -= n;
    return (s->held >> s->live) & ((1 << n) - 1);
}

int main(void) {
    unsigned char bytes[2] = {0xaf, 0x50};
    Reader r = {bytes, 0, 2, {0, 0, 0, 0}, 0, 0};
    int a = take(&r, 3), b = take(&r, 4), c = take(&r, 6);
    printf("%d %d %d\n", a, b, c);
    return 0;
}
