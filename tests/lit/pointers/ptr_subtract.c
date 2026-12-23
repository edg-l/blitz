// EXIT: 0
// Pointer subtraction should return element count, not byte count.
int main() {
    int a[4];
    int *p0 = &a[0];
    int *p3 = &a[3];
    long diff = p3 - p0;
    if (diff != 3) { return 1; }
    if (p0 - p3 != -3) { return 2; }
    return 0;
}
