// `offsetof` by way of a null pointer, where only a constant can be.
// OUTPUT: 22 25 16
//
// EXIT: 0
extern int printf(const char *f, ...);

struct inner { char c; short s[3]; };
struct outer { int i; union { double d; struct inner in[2]; } u; char last; };

char room[(unsigned long)&((struct outer *)0)->u.in[1].s[2]];
static long where = (unsigned long)&((struct outer *)0)->last + 1;
enum { AT = (unsigned long)&((struct outer *)0)->u.in[1] };

int main() {
    switch (where) {
        case (unsigned long)&((struct outer *)0)->last + 1: printf("%d %ld %d\n", (int)sizeof room, where, AT);
    }
    return 0;
}
