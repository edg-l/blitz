// Decimal numbers separated by spaces, read from a string and summed, then written back.
//
// The first loops of every parser: classify a byte, act on it, move on, and end at a
// zero byte. Writing divides by the constant ten.

// OUTPUT: 597786
// EXIT: 0

extern int printf(char* fmt, ...);

__attribute__((noinline)) int sum_text(char* text) {
    int sum = 0;
    char* at = text;
    while (*at != 0) {
        while (*at == 32) {
            at = at + 1;
        }
        int sign = 1;
        if (*at == 45) {
            sign = 0 - 1;
            at = at + 1;
        }
        int value = 0;
        while (*at >= 48 && *at <= 57) {
            value = value * 10 + (*at - 48);
            at = at + 1;
        }
        sum = (sum + sign * value) & 1048575;
    }
    return sum;
}

__attribute__((noinline)) char* write_number(char* to, int value) {
    char digits[12];
    int n = 0;
    if (value < 0) {
        *to = 45;
        to = to + 1;
        value = 0 - value;
    }
    while (value > 9) {
        digits[n] = 48 + value % 10;
        value = value / 10;
        n = n + 1;
    }
    digits[n] = 48 + value;
    while (n >= 0) {
        *to = digits[n];
        to = to + 1;
        n = n - 1;
    }
    return to;
}

int main(int argc, char** argv) {
    char text[1024];
    int chk = 0;
    int reps = 40 * argc;
    int x = argc;
    for (int r = 0; r < reps; r = r + 1) {
        char* end = text;
        for (int i = 0; i < 100; i = i + 1) {
            x = (x * 1103 + 12345) & 1048575;
            end = write_number(end, (x >> (x & 15)) - 500);
            *end = 32;
            end = end + 1;
        }
        *(end - 1) = 0;
        chk = (chk + sum_text(text)) & 1048575;
    }
    printf("%d\n", chk);
    return 0;
}
