// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// typedef, enum, union, members without a name, static locals and `sizeof` of an expression.
// OUTPUT: 8 1 -2 9 6
// OUTPUT: 24 8 2 4 8
// OUTPUT: 431 8 200
// EXIT: 0

extern int printf(char *fmt, ...);

typedef unsigned char byte;
typedef byte block[4][2];
typedef enum { RED, GREEN = 5, BLUE } colour;
typedef struct node {
    struct node *next;
    union {
        long whole;
        byte bytes[8];
    };
    struct { short x, y; } at;
    colour paint;
} node;

static int count(void) {
    static int calls = 40;
    static byte seen[3];
    seen[calls % 3]++;
    calls += 1;
    return calls * 10 + seen[1];
}

static int shadow(int node) {
    int byte = node + 1;
    {
        typedef long byte;
        return sizeof(byte);
    }
    return byte;
}

int main(void) {
    node a, b;
    a.next = &b;
    a.next->whole = 0x0102030405060708;
    b.at.x = -2, b.at.y = 9;
    b.paint = BLUE;
    printf("%d %d %d %d %d\n", b.bytes[0], b.bytes[7], b.at.x, b.at.y, b.paint);
    block grid;
    grid[3][1] = 200;
    printf("%d %d %d %d %d\n", (int)sizeof(node), (int)sizeof grid, (int)sizeof(grid[0]),
           (int)sizeof b.at, (int)sizeof(1 ? a.paint : 2l));
    count();
    count();
    printf("%d %d %d\n", count(), shadow(1), grid[3][1]);
    return 0;
}
