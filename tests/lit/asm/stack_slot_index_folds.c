// `kept[i]` for a stack array not at the bottom of the frame is
// `[rsp + i + offset]`, whichever operand of the add the array's address is:
// at scale 1 base and index are interchangeable, and only the base folds a
// stack slot into the frame register's displacement.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// EXIT: 64

int main(int argc, char** argv) {
    unsigned char stream[512];
    unsigned char kept[512];
    int seed = argc * 23;
    for (int i = 0; i < 512; i = i + 1) {
        stream[i] = (unsigned char)((i * 41 + seed) & 255);
        kept[i] = 0;
    }
    return stream[argc] + kept[argc + 1];
}

// CHECK-LABEL: # main
// CHECK: mov {{.*}}BYTE PTR [rsp+{{[a-z0-9]+}}*1+0x200]
// CHECK-NOT: lea {{.*}}[rsp+0x200]
