// RUN: %tinyc -O1 --emit-asm %s | %blitztest %s
// A constant stored to memory is the store's immediate, not a register the
// constant is first materialized into.

struct P { int x; int y; long tag; };

__attribute__((noinline)) int store_consts(struct P *p, int n) {
  p->x = 3;
  p->y = 7;
  p->tag = 11;
  return p->x + n;
}

// The register would be dead only on the way round the loop.
__attribute__((noinline)) void mark(char *p, int n, int step) {
  for (int i = 0; i < n; i = i + step) {
    p[i] = 1;
  }
}

int main() {
  struct P q;
  char marks[8];
  mark(marks, 8, 2);
  if (marks[6] != 1) {
    return 1;
  }
  return store_consts(&q, 39);
}

// CHECK-LABEL: # store_consts
// CHECK: mov    DWORD PTR [{{[^]]+}}],0x3
// CHECK: mov    DWORD PTR [{{[^]]+}}],0x7
// CHECK-NOT: mov    {{e[a-z0-9]+}},0x7
// CHECK-LABEL: # mark
// CHECK: mov    BYTE PTR [{{[^]]+}}],0x1

// EXIT: 42
