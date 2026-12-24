// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// A loop's address read again after the loop: only the loop's own reads become a pointer's.
// OUTPUT: 2 1 15
// EXIT: 0

extern int printf(char *fmt, ...);

struct counter { unsigned char digits[16]; };

static void step(struct counter *c) {
    int i;
    for (i = 15; i >= 1; --i) {
        if (c->digits[i] == 255) {
        }
    }
    c->digits[i] += 1;
}

int main(int argc, char **argv) {
    struct counter c;
    for (int i = 0; i < 16; i++) c.digits[i] = i;
    step(&c);
    step(&c);
    printf("%d %d %d\n", c.digits[0], c.digits[1], c.digits[15]);
    return 0;
}
