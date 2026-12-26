// A tokenizer that leaves its loop in three ways, one of them past a statement of its
// own, and returns the state it left in. The copies' states meet in front of the `return`.

// RUN: %tinyc %s --emit-asm 2>&1
// OUTPUT: 4 5
// OUTPUT: 5 5
// OUTPUT: 1 2
// OUTPUT: 7 9
// OUTPUT: 0 0
// OUTPUT: 0 1
// EXIT: 0

extern int printf(char* fmt, ...);

enum State { START, INVALID, SIGN, EXPONENT_SIGN, INTEGER, FRACTION, EXPONENT, SCIENTIFIC };

// CHECK-LABEL: # scan
// CHECK-NOT: cmp    {{[a-z0-9]+}},0x7
// CHECK-LABEL: # main
__attribute__((noinline))
int scan(unsigned char** at, int* seen) {
    unsigned char* p = *at;
    int state = START;
    for (; *p && state != INVALID; p++) {
        unsigned char c = *p;
        if (c == ',') {
            p++;
            break;
        }
        int digit = c >= '0' && c <= '9';
        switch (state) {
            case START:
                if (digit) state = INTEGER;
                else if (c == '+' || c == '-') state = SIGN;
                else if (c == '.') state = FRACTION;
                else { state = INVALID; seen[INVALID]++; }
                seen[START]++;
                break;
            case SIGN:
                if (digit) state = INTEGER;
                else if (c == '.') state = FRACTION;
                else state = INVALID;
                seen[SIGN]++;
                break;
            case INTEGER:
                if (c == '.') { state = FRACTION; seen[INTEGER]++; }
                else if (!digit) { state = INVALID; seen[INTEGER]++; }
                break;
            case FRACTION:
                if (c == 'e' || c == 'E') { state = EXPONENT_SIGN; seen[FRACTION]++; }
                else if (!digit) { state = INVALID; seen[FRACTION]++; }
                break;
            case EXPONENT_SIGN:
                if (c == '+' || c == '-') state = EXPONENT;
                else state = INVALID;
                seen[EXPONENT_SIGN]++;
                break;
            case EXPONENT:
                if (digit) state = SCIENTIFIC;
                else state = INVALID;
                seen[EXPONENT]++;
                break;
            case SCIENTIFIC:
                if (!digit) { state = INVALID; seen[INVALID]++; }
                break;
        }
    }
    *at = p;
    return state;
}

int main(int argc, char** argv) {
    char* inputs[6];
    inputs[0] = "5012,7";
    inputs[1] = "-1.5,";
    inputs[2] = "1T3.4e4z";
    inputs[3] = "+0.64e-12";
    inputs[4] = "";
    inputs[5] = ",5";
    int seen[8];
    for (int i = 0; i < 8; i = i + 1) seen[i] = 0;
    for (int i = 0; i < 6; i = i + 1) {
        unsigned char* p = (unsigned char*)inputs[i];
        int state = scan(&p, seen);
        printf("%d %d\n", state, (int)(p - (unsigned char*)inputs[i]));
    }
    return 0;
}
