// A sum over every other element, done a vector at a time: the vector reads
// the elements between too, every lane is summed, and the fold at the exit
// keeps the even lanes. `odd` has 99 elements and the loop reads 0, 2, ...,
// 98, so a vector over the last iteration would read element 99, past the
// array; that iteration is left to the scalar tail. The second loop starts
// at 1 and has a remainder of its own.

// RUN: %tinyc %s --emit-asm 2>&1
// CHECK-LABEL: # main
// CHECK: pshufd
// OUTPUT: 7400
// OUTPUT: 7252
// EXIT: 0

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int odd[99];
    for (int i = 0; i < 99; i = i + 1) {
        odd[i] = i * 3 + argc;
    }
    int evens = 0;
    for (int i = 0; i < 99; i = i + 2) {
        evens = evens + odd[i];
    }
    int odds = 0;
    for (int i = 1; i < 98; i = i + 2) {
        odds = odds + odd[i];
    }
    printf("%d\n", evens);
    printf("%d\n", odds);
    return 0;
}
