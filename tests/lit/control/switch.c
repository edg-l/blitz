// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s
// `switch` with cases that fall through, repeat a body, sit in a loop and compare unsigned.
// OUTPUT: 1,-1,15,15,5,-1,14,77,-1,
// OUTPUT: 1 2 3 4 5 0
// OUTPUT: 203003 2000
// OUTPUT: 7 hello w....
// EXIT: 0

extern int printf(char *fmt, ...);
enum { LOW = -3, HIGH = 1000000 };

__attribute__((noinline)) int dense(int x) {
    int r = 0;
    switch (x) {
    case LOW:
        r = 1;
        break;
    case 0:
    case 1:
        r = 10;
    case 2:
        r += 5;
        break;
    default:
        r = -1;
        break;
    case HIGH:
        return 77;
    case 7: {
        int inner = x * 2;
        r = inner;
    }
    }
    return r;
}

__attribute__((noinline)) int wide(unsigned long x) {
    switch (x) {
    case 0xffffffffffffffff: return 1;
    case 0x8000000000000000: return 2;
    case 5: return 3;
    case 6: return 4;
    case 1ul << 40: return 5;
    }
    return 0;
}

__attribute__((noinline)) int loop(char *text) {
    int digits = 0;
    int others = 0;
    for (int i = 0; text[i]; i++) {
        switch (text[i]) {
        case ' ':
            continue;
        case '0': case '1': case '2': case '3':
            digits++;
            break;
        case '!':
            goto out;
        default:
            others++;
        }
        switch (others) {
        case 2:
            digits += 100;
        }
    }
out:
    return digits * 1000 + others;
}

// The loop is entered in the middle of its body.
__attribute__((noinline)) int copy(char *to, char *from, int count) {
    int rounds = (count + 3) / 4;
    int i = 0;
    switch (count % 4) {
    case 0: do { to[i] = from[i]; i++;
    case 3:      to[i] = from[i]; i++;
    case 2:      to[i] = from[i]; i++;
    case 1:      to[i] = from[i]; i++;
            } while (--rounds > 0);
    }
    return i;
}

int main(void) {
    int inputs[9] = {LOW, -1, 0, 1, 2, 3, 7, HIGH, HIGH + 1};
    for (int i = 0; i < 9; i++) printf("%d,", dense(inputs[i]));
    printf("\n%d %d %d %d %d %d\n", wide(-1), wide(1ul << 63), wide(5), wide(6), wide(1ul << 40), wide(7));
    printf("%d %d\n", loop("a 1 2 b 3 c"), loop("01!23"));
    char to[12] = "...........";
    int n = copy(to, "hello world", 7);
    printf("%d %s\n", n, to);
    return 0;
}
