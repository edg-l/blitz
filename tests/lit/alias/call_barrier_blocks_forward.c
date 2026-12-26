// RUN: %tinyc %s --emit-ir 2>&1 | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// PASSES: -inlining
// EXIT: 107

// A call acts as a barrier for memory it can reach: the local's address was handed out, and
// the second call stores through it.

int *kept;

int keep(int *p) { kept = p; return 6; }

int bump(void) { *kept = *kept + 100; return 0; }

int main() {
    int a[1];
    int v = keep(a);
    a[0] = v;
    bump();
    a[0] = a[0] + 1;
    return a[0];
}

// CHECK-LABEL: function main
// The read of a[0] after bump() must remain as a real load.
// CHECK: load
