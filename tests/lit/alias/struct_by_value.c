// RUN: %tinyc %s --emit-asm 2>&1 | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// OUTPUT: -1 5 3 0 1048579 66 200 7
// EXIT: 0
// A small struct is copied whole and read a member at a time. Its members are pieces of the
// copied value, and storing one replaces a part of it: none of it needs the stack.

int printf(char *f, ...);

typedef struct { unsigned type : 3; unsigned val : 29; } Ref;
typedef struct { unsigned char a; unsigned char b; unsigned short c; int d; } Mixed;

static int same(Ref a, Ref b) { return a.type == b.type && a.val == b.val; }

__attribute__((noinline)) int type_of(Ref r) {
    Ref none;
    none.type = 0;
    none.val = 0;
    if (same(r, none)) { return -1; }
    return r.type;
}

__attribute__((noinline)) int mixed(Mixed m, int part) {
    Mixed n = m;
    n.b = 200;
    if (part == 0) { return n.a; }
    if (part == 1) { return n.b; }
    return n.d;
}

__attribute__((noinline)) Ref with_val(Ref r, int v) {
    r.val = v;
    return r;
}

// CHECK-LABEL: # type_of
// CHECK-NOT: [rsp
// CHECK-LABEL: # mixed
// CHECK-NOT: [rsp
// CHECK-LABEL: # with_val
// CHECK-NOT: [rsp
// CHECK-LABEL: # main

int main() {
    Ref zero = {0, 0};
    Ref five = {5, 0};
    Ref three = {3, 9};
    Ref far = with_val(three, 1048579);
    Mixed m = {66, 1, 2, 7};
    printf("%d %d %d %d %d ", type_of(zero), type_of(five), type_of(far), type_of(with_val(zero, 4)), far.val);
    printf("%d %d %d\n", mixed(m, 0), mixed(m, 1), mixed(m, 2));
    return 0;
}
