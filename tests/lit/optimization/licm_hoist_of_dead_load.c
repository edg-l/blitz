// OUTPUT: 7 -26
// EXIT: 0

// The branch is constant once the parameters that never change are gone, and the
// store it guards was the only reader of `v9`. The load goes, and the index computed
// from it in front of the loop has to go with it.

extern int printf(char* fmt, ...);

int main() {
    int arr[8];
    int v1 = 7;
    int v3 = 7;
    int v4 = -26;
    int v5 = -26;
    int v7 = -18;
    int v9 = -33;
    arr[(-85) & 7] = (((v7 * 56) * (v5 % 2)) / 11);
    v9 = arr[((((-58 & 1023) ^ 197) + (v7 - v1))) & 7];
    for (int i = 0; i < 6; i++) {
        if ((v7 < ((v3 & 1023) ^ 35))) {
        } else {
            arr[(v9) & 7] = ((v4 & 255) << 2);
        }
    }
    printf("%d %d\n", v1, v4);
    return 0;
}
