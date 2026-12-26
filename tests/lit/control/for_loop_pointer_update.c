// PASSES: -vectorize
// EXIT: 15
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// CHECK-LABEL: # main
// The array is a stack slot, so its base is the stack pointer plus a fixed
// offset: the access is `[rsp + i*4 + offset]` and no register holds the base.
// CHECK-NOT: lea    {{[a-z0-9]+}},[rsp
// CHECK: mov    {{[a-z0-9]+}},DWORD PTR [rsp+{{[a-z0-9]+}}*4{{[-+]0x[0-9a-f]+}}]
// The header's test is copied onto the back edge, so the loop closes on the
// conditional and no unconditional jump closes it.
// CHECK: cmp    {{[a-z0-9]+}},0x5
// CHECK: jl
// CHECK-NOT: jmp

int main() {
    int arr[5];
    int* p = arr;
    for (int i = 0; i < 5; i = i + 1) {
        *(p + i) = i + 1;
    }
    int sum = 0;
    for (int i = 0; i < 5; i = i + 1) {
        sum = sum + *(p + i);
    }
    return sum;
}
