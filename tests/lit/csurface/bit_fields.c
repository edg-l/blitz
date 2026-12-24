// OUTPUT: 24 8 4
// OUTPUT: cdbc2a0065c90000ece56641e3badcfeffffffff00000000
// OUTPUT: 184e000000000000ffffffffff0000000000000000000000
// OUTPUT: 013e00000400000000b0ffff000000000007000000000000
// OUTPUT: 5 -7 2748 2 101 1 100 -123456789012 16702650 4294967295
// OUTPUT: 5 13 2761 3 101 0 89 -123456789013 74565 0
// OUTPUT: 6dc93a0065b20000ebe56641e34523010000000000000000
// OUTPUT: 1
// OUTPUT: 5 13 2761 3 101 0 89 -123456789013 74565 0
// OUTPUT: 1 13 0 0 0 0 0 0 1 0
// OUTPUT: 13 13
// OUTPUT: 7
// OUTPUT: 90 -1 0 23130
// OUTPUT: 1 1073741832 -15
// OUTPUT: 7
// OUTPUT: 1 1 3 1 301
//
// EXIT: 0

extern int printf(char *fmt, ...);
extern void *memset(void *at, int byte, unsigned long size);

enum color { RED, GREEN, BLUE, WHITE };

// Fields that share a byte, cross one, and begin anew after a zero width.
struct mixed {
    unsigned int a : 3;
    int b : 5;
    unsigned int c : 12;
    enum color d : 2;
    int : 0;
    char e;
    unsigned char f : 1, g : 7;
    long h : 40;
    unsigned long i : 24;
    unsigned int whole : 32;
};

// A char in the first byte of the int its neighbours are declared with.
struct packed {
    char first;
    int low : 4;
    int high : 20;
    short last;
};

union either {
    unsigned int word;
    struct {
        unsigned int sign : 1;
        unsigned int rest : 31;
    };
    int five : 5;
};

struct outer {
    int before;
    struct {
        unsigned int x : 4;
        unsigned int y : 4;
    };
    volatile unsigned int ready : 1;
    volatile unsigned int state : 9;
};

struct mixed global = {5, -7, 0xabc, BLUE, 'e', 1, 100, -123456789012, 0xfedcba, 0xffffffff};
struct mixed named = {.c = 77, .h = -1, .b = 3, .c = 78};
struct packed list[3] = {{1, -2, 3, 4}, {.high = -5}, [2].low = 7};

void bytes(void *object, int size) {
    unsigned char *at = (unsigned char *)object;
    for (int i = 0; i < size; i++) printf("%02x", (int)at[i]);
    printf("\n");
}

void show(struct mixed *m) {
    printf("%d %d %d %d %d ", (int)m->a, m->b, (int)m->c, (int)m->d, (int)m->e);
    printf("%d %d %ld %ld %u\n", (int)m->f, (int)m->g, (long)m->h, (long)m->i, m->whole);
}

__attribute__((noinline)) void change(struct mixed *m, int k) {
    m->a = k;
    m->b = k;
    m->c += k;
    m->d = WHITE;
    m->g = m->c >> 3;
    m->h -= 1;
    m->i = ~m->i;
    m->f ^= 1;
    m->whole++;
}

// Three bits of an unsigned int are an int, so the comparison is of signed values.
__attribute__((noinline)) int is_promoted(struct mixed *m) {
    return m->a - 8 < 0;
}

int main(void) {
    printf("%d %d %d\n", (int)sizeof(struct mixed), (int)sizeof(struct packed), (int)sizeof(union either));
    bytes(&global, (int)sizeof(global));
    bytes(&named, (int)sizeof(named));
    bytes(list, (int)sizeof(list));
    show(&global);
    change(&global, 13);
    show(&global);
    bytes(&global, (int)sizeof(global));
    printf("%d\n", is_promoted(&global));

    struct mixed copy = global;
    show(&copy);
    struct mixed local = {.a = 9 & 7, .b = global.b, .i = 1};
    show(&local);
    printf("%d ", local.b++);
    printf("%d\n", --local.b);
    printf("%d\n", (int)(local.a = 7));

    // What is stored next to `first` and `last` leaves them alone.
    struct packed p;
    memset(&p, 0x5a, sizeof(p));
    p.low = -1;
    p.high = 0;
    printf("%d %d %d %d\n", (int)p.first, p.low, p.high, (int)p.last);

    union either u;
    u.word = 0x80000011;
    printf("%d %u %d\n", (int)u.sign, (unsigned int)u.rest, u.five);
    u.rest = 3;
    printf("%x\n", u.word);

    struct outer o = {1, {2, 3}, 1, 300};
    o.x = o.y + 14;
    o.state += o.ready;
    printf("%d %d %d %d %d\n", o.before, (int)o.x, (int)o.y, (int)o.ready, (int)o.state);
    return 0;
}
