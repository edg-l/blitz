// RUN: %tinyc %s -o %t && %t
// EXIT: 0
// OUTPUT: 0 1 2 10 11 12
// OUTPUT: 12 24 96
// OUTPUT: 231 23 119
//
// Every element of an array of arrays is its own: the first index steps over whole rows,
// however the dimensions differ.

extern int printf(char* fmt, ...);

struct Grid {
    short cells[3][5];
    int after;
};

int main() {
    int m[2][3];
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            m[i][j] = i * 10 + j;
        }
    }
    printf("%d %d %d %d %d %d\n", m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]);
    int cube[2][3][4];
    printf("%d %d %d\n", (int)((char*)&m[1][0] - (char*)&m[0][0]), (int)sizeof(int[2][3]),
           (int)sizeof(int[2][3][4]));
    for (int i = 0; i < 24; i++) {
        cube[i / 12][i / 4 % 3][i % 4] = i;
    }
    int sum = 0;
    for (int i = 0; i < 24; i++) {
        sum = sum + (cube[i / 12][i / 4 % 3][i % 4] == i) * i;
    }
    struct Grid g;
    g.after = 119;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 5; j++) {
            g.cells[i][j] = (short)(i * 10 + j);
        }
    }
    printf("%d %d %d\n", sum - 45, g.cells[2][3], g.after);
    return 0;
}
