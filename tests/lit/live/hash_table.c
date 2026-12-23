// An open-addressed hash table with 64-bit keys: insert, look up, count.
//
// The probe loop is short and its length depends on the data. The key goes through a
// 64-bit multiply and a shift, and the index into two arrays of different widths.

// OUTPUT: 448272
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int slot_of(unsigned long* keys, unsigned long key) {
    unsigned long h = key * 11400714819323198485u;
    int at = (int)(h >> 54);
    while (keys[at] != 0 && keys[at] != key) {
        at = (at + 1) & 1023;
    }
    return at;
}

int main(int argc, char** argv) {
    unsigned long keys[1024];
    int values[1024];
    int chk = 0;
    int reps = 20 * argc;
    unsigned long x = argc;
    for (int r = 0; r < reps; r = r + 1) {
        for (int i = 0; i < 1024; i = i + 1) {
            keys[i] = 0;
            values[i] = 0;
        }
        unsigned long start = x;
        for (int i = 0; i < 600; i = i + 1) {
            x = x * 6364136223846793005 + 1442695040888963407;
            int at = slot_of(keys, x | 1);
            keys[at] = x | 1;
            values[at] = values[at] + i;
        }
        x = start;
        for (int i = 0; i < 700; i = i + 1) {
            x = x * 6364136223846793005 + 1442695040888963407;
            chk = (chk + values[slot_of(keys, x | 1)]) & 1048575;
        }
    }
    printf("%d\n", chk);
    return 0;
}
