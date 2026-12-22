// A constant field offset is a displacement, not an index register.
//
// Both stores and the load address the same base with an immediate offset; a
// form that materializes the offset into a register costs a `mov`, a register,
// and an address computation nothing else reads.
struct P { int x; int y; long tag; };

__attribute__((noinline)) long f(struct P *p) {
    p->tag = 5;
    p->x = 3;
    return p->tag;
}

int main() {
    struct P q;
    return (int)f(&q);
}

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # f
// CHECK: mov    QWORD PTR [rdi+0x8],
// CHECK-NOT: [{{[a-z0-9]+}}+{{[a-z0-9]+}}*1]
// EXIT: 5
