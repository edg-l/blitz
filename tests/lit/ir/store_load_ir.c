// RUN: %tinyc %s --emit-ir 2>&1
// PASSES: -store-forwarding
// Verifies the raw shape of stack_addr / store / load IR construction.
// Store-to-load forwarding is disabled so the load is not eliminated.
// Both addresses fold into their instruction, so neither has a register.
// CHECK: store I32 stack_addr(0)
// CHECK: load I32 stack_addr(0)
int main() {
    int x = 42;
    int *p = &x;
    return *p;
}
