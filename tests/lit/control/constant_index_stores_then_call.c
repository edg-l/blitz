// Regression: constant-index array stores in same block as a call.
// The barrier scheduler must schedule StackAddr and Addr nodes before
// the stores that use them, even when the same StackAddr is also a
// call argument at a later barrier position.
// RUN: %tinyc %s --emit-asm | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// EXIT: 42

// CHECK-LABEL: # main
// A store whose address nothing else names encodes the frame address itself
// and needs no stack address. `arr + 3` is also the call's argument, so its
// stack address is computed -- a copy of RSP, since the array is at offset 0 --
// and must come before the store through it.
// CHECK-COUNT-3: mov    DWORD PTR [rsp{{(\+0x[0-9a-f]+)?}}],0x
// CHECK: mov    {{[a-z0-9]+}},rsp
// CHECK: mov    DWORD PTR
// CHECK: call
//
// The call is kept out of tail position below, or lowering would turn it into a
// jump to `identity` and there would be no call here to order the stores against.

__attribute__((noinline))
int identity(int *p) {
    return p[0];
}

int main() {
    int arr[4];
    arr[0] = 10;
    arr[1] = 12;
    arr[2] = 20;
    arr[3] = 42;
    int r = identity(arr + 3);
    return r + arr[0] - 10;
}
