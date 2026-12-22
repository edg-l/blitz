// Bytes and words folded into a wider total by an operation that is not a sum. The
// instructions that add up bytes and pairs of words do not serve them.
// OUTPUT: 16 237
// OUTPUT: 143 128
// OUTPUT: 17612 15080

int printf(char* f, ...);
__attribute__((noinline)) int fold_xor(unsigned char* p, int n) { int t = 0; for (int i = 0; i < n; i++) { t = t ^ p[i]; } return t; }
__attribute__((noinline)) int fold_or(unsigned char* p, int n) { int t = 0; for (int i = 0; i < n; i++) { t = t | p[i]; } return t; }
__attribute__((noinline)) int fold_and(unsigned char* p, int n) { int t = 255; for (int i = 0; i < n; i++) { t = t & p[i]; } return t; }
__attribute__((noinline)) int xor_words(short* p, int n) { int t = 0; for (int i = 0; i < n; i++) { t = t ^ p[i]; } return t; }
int main() {
    unsigned char b[100];
    short w[100];
    for (int i = 0; i < 100; i++) { b[i] = i * 7 + 129; w[i] = i * 331 - 9000; }
    printf("%d %d\n", fold_xor(b, 100), fold_xor(b, 37));
    printf("%d %d\n", fold_or(b, 3), fold_and(b, 2));
    printf("%d %d\n", xor_words(w, 100), xor_words(w, 41));
    return 0;
}
