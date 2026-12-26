// Adjacent bit-fields are written in units that are the same for each of them, so a write that
// follows another neither waits for a narrower store nor leaves one behind.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
//
// CHECK-LABEL: # fill
// CHECK-NOT: BYTE PTR
// CHECK: mov    QWORD PTR [rdi],
// CHECK-NOT: PTR [rdi],
// CHECK: mov    DWORD PTR [rdi+0x8],
// CHECK: ret
//
// OUTPUT: 12345 1 0 0 0 90 5 16 78 15 90 -77 77000 23130 90 2 11 90 26 90 90 -370086 23130 11117788 0
// EXIT: 0
extern int printf(const char *f, ...);

struct string {
    unsigned length : 31;
    unsigned char wide : 1;
    unsigned hash : 30;
    unsigned char type : 2;
    unsigned next;
};

__attribute__((noinline)) void fill(struct string *s, int length, int wide) {
    s->wide = wide;
    s->length = length;
    s->type = 0;
    s->hash = 0;
    s->next = 0;
}

// The members around a run, and the byte behind one that is not of a power of two, stay as they are.
struct around {
    char before;
    unsigned char a : 3, b : 5;
    unsigned char c : 7;
    unsigned char d : 6;
    char after;
    int e : 9;
    int : 0;
    int f : 20;
    short g;
};

__attribute__((noinline)) void set(struct around *x, int n) {
    x->a = n;
    x->c = n + 1;
    x->d = n + 2;
    x->b = n + 3;
    x->e = -n;
    x->f = n * 1000;
}

int main(void) {
    struct string s;
    for (unsigned i = 0; i < sizeof s; i++) ((unsigned char *)&s)[i] = 0xff;
    fill(&s, 12345, 3);
    printf("%d %d %d %d %u ", s.length, s.wide, s.hash, s.type, s.next);
    struct around x[2];
    for (unsigned i = 0; i < sizeof x; i++) ((unsigned char *)x)[i] = 0x5a;
    set(x, 77);
    for (int i = 0; i < 2; i++)
        printf("%d %d %d %d %d %d %d %d %d ", x[i].before, x[i].a, x[i].b, x[i].c, x[i].d, x[i].after, x[i].e, x[i].f, x[i].g);
    // The end of one store lies in the next, wider one.
    unsigned char raw[16] = {0};
    *(short *)(raw + 4) = 0x1234;
    raw[7] = 9;
    *(int *)(raw + 4) = 0x55667788;
    *(short *)(raw + 6) = 0x1111;
    printf("%x %x\n", *(int *)(raw + 4), raw[8]);
    return 0;
}
