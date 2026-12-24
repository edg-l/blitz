// Packed structs: members at any address, in arrays, in one another and passed by value.
// OUTPUT: 2 8 15 24 9
// OUTPUT: 7766554466443300 8877665588666633 99887766aa889966 aa998877ccaacc99 
// OUTPUT: 5 1006 15 7
// OUTPUT: 15153 1006 99 13
//
// EXIT: 0
extern int printf(const char *format, ...);

typedef struct { unsigned short v; } __attribute__((packed)) half;
typedef union { unsigned int v; unsigned long w; } __attribute__((__packed__)) word;
struct __attribute__((packed)) record { char tag; int number; double real; short last; };
struct outer { char c; struct record inner; long l; };
struct __attribute__((packed)) holds { char c; struct { char a; int b; } inside; };
struct __attribute__((packed)) small { char a; int b; };

static struct record table[3] = {{1, 2, 3.5, 4}, {5, 6, 7.5, 8}, {9, 10, 11.5, 12}};

__attribute__((noinline)) unsigned long read(const void *at) {
    return ((const word *)at)->w + ((const half *)at)->v + ((const word *)at)->v;
}

__attribute__((noinline)) struct record change(struct record r, struct small s) {
    r.number += s.b;
    r.real *= 2;
    r.last = s.a;
    return r;
}

__attribute__((noinline)) double total(const struct record *r, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += r[i].number * r[i].real + r[i].tag;
    return sum;
}

int main() {
    printf("%lu %lu %lu %lu %lu\n", sizeof(half), sizeof(word), sizeof(struct record), sizeof(struct outer), sizeof(struct holds));
    unsigned char bytes[16];
    for (int i = 0; i < 16; i++) bytes[i] = i * 17;
    for (int i = 0; i < 4; i++) printf("%lx ", read(bytes + i));
    struct small s = {7, 1000};
    struct record r = change(table[1], s);
    printf("\n%d %d %g %d\n", r.tag, r.number, r.real, r.last);
    table[2] = r;
    struct outer o = {1, table[2], 99};
    printf("%g %d %ld %ld\n", total(table, 3), o.inner.number, o.l, (long)&((struct record *)0)->last);
    return 0;
}
