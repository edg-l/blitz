// A branch whose two ways out both move values, with the way it jumps to laid out next.
//
// The moves of the other way sit between it and that block, so it needs a jump past them.
//
// OUTPUT: 18057073238278
//
// EXIT: 0
extern int printf(char* fmt, ...);
__attribute__((noinline)) unsigned long run(int* start, int left) {
    unsigned long v0 = (unsigned long)start[0];
    unsigned long v1 = (unsigned long)start[1];
    unsigned long v2 = (unsigned long)start[2];
    unsigned long v3 = (unsigned long)start[3];
    unsigned long v4 = (unsigned long)start[4];
    unsigned long v5 = (unsigned long)start[5];
    unsigned long v6 = (unsigned long)start[6];
    unsigned long v7 = (unsigned long)start[7];
    unsigned long v8 = (unsigned long)start[8];
    unsigned long v9 = (unsigned long)start[9];
    unsigned long v10 = (unsigned long)start[10];
    unsigned long v11 = (unsigned long)start[11];
    unsigned long v12 = (unsigned long)start[12];
    unsigned long v13 = (unsigned long)start[13];
    unsigned long v16 = (unsigned long)start[16];
    unsigned long v17 = (unsigned long)start[17];
    do {
        v16 = v16 ^ v17;
        v1 = v1 + v4;
        v9 = v9 ^ v17;
        v8 = v8 + v12;
        v13 = v13 - v3;
        v6 = v6 + v6;
        if ((v1 & 7ul) == 3ul) break;
        v12 = v12 + 56ul;
        v9 = v9 + 7ul;
        v11 = v11 + v6;
        v10 = v10 - v13;
        v4 = v4 ^ v1;
        v0 = v0 ^ 3ul;
        v7 = v7 - v11;
        v3 = v3 + 25ul;
        v5 = v5 + v8;
        v2 = v2 + v3;
    } while (left > 0 && !((v0 & 1ul) == 0ul));
    unsigned long total = 0ul;
    total = total * 31ul + (unsigned long)v0;
    total = total * 31ul + (unsigned long)v2;
    total = total * 31ul + (unsigned long)v4;
    total = total * 31ul + (unsigned long)v5;
    total = total * 31ul + (unsigned long)v7;
    total = total * 31ul + (unsigned long)v9;
    total = total * 31ul + (unsigned long)v10;
    total = total * 31ul + (unsigned long)v12;
    return total;
}
int main(void) {
    int start[21] = {0};
    start[0] = 619;
    start[1] = 850;
    start[2] = 797;
    start[3] = 387;
    start[4] = 743;
    start[5] = 259;
    start[6] = 138;
    start[7] = 476;
    start[8] = 454;
    start[9] = 899;
    start[10] = 758;
    start[11] = 897;
    start[12] = 1;
    start[13] = 7;
    start[17] = 545;
    unsigned long total = run(start, 12);
    printf("%lu\n", total);
}
