// EXIT: 0
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// ternary branches: compare and conditional jump. Both arms of each ternary
// yield a constant, so the merge carries no parameter and what is left is the
// compare against the constant.
// CHECK: cmp
// CHECK: j

int ten = 10;

int main() {
    int x = ten;
    // basic ternary
    int a = x > 5 ? 1 : 0;
    if (a != 1) { return 1; }

    // ternary selecting the else branch
    int b = x < 5 ? 100 : 200;
    if (b != 200) { return 2; }

    // nested ternary (right-associative), same comparison reused cross-block
    int c = x > 20 ? 1 : x > 5 ? 2 : 3;
    if (c != 2) { return 3; }

    // ternary as abs(x)
    int y = 0 - x;
    int d = y > 0 ? y : 0 - y;
    if (d != 10) { return 4; }

    return 0;
}
