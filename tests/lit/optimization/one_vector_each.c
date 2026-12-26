// RUN: %tinyc %s --emit-asm 2>&1 | %blitztest %s
// RUN: %tinyc %s -o %t && %t
// OUTPUT: 0.5 -6888.0 -8220.0 -9664.0 -11220.0
// EXIT: 0
// A loop over as many elements as a vector has runs once, so it is straight code. What one stores
// in a local array the next one takes from a register, and nothing asks whether the array
// overlaps the memory behind a pointer.

int printf(char *f, ...);

// CHECK-LABEL: # weighted
// CHECK: mulps
// CHECK-NOT: XMMWORD PTR [rsp
// CHECK-NOT: cmp
// CHECK: ret
__attribute__((noinline)) float weighted(const float *z, const float *w, float *out) {
    float a[4], b[4];
    for (int j = 0; j < 4; j++) { b[j] = z[j] * w[1] + z[j + 4] * w[0]; a[j] = z[j] * w[0] - z[j + 4] * w[1]; }
    for (int j = 0; j < 4; j++) { b[j] += z[j + 8] * w[3] + z[j + 12] * w[2]; a[j] += z[j + 8] * w[2] - z[j + 12] * w[3]; }
    for (int j = 0; j < 4; j++) { b[j] *= a[j]; }
    for (int j = 0; j < 4; j++) { b[j] += a[j]; }
    for (int j = 0; j < 4; j++) { out[j] = b[j]; }
    return w[0];
}

// CHECK-LABEL: # main

int main() {
    float z[16], w[4], out[4];
    for (int i = 0; i < 16; i++) z[i] = i + 1;
    for (int i = 0; i < 4; i++) w[i] = i * 2 + 0.5f;
    float last = weighted(z, w, out);
    printf("%.1f %.1f %.1f %.1f %.1f\n", last, out[0], out[1], out[2], out[3]);
    return 0;
}
