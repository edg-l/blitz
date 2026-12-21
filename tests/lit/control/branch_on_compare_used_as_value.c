// A comparison used both as a value and as a branch condition, with a call
// between the two uses.
//
// One compare serves both readers, and the branch read it only through the
// CFG, where nothing that walks a schedule could see it. The barrier sort moved
// the compare to the end of its group to keep it next to the branch, which put
// it after the `cmove` that also reads it, and the call came after that: the
// `cmove` read stale flags and the `je` read printf's. The branch's read is now
// a `BranchCond` pseudo at the end of the schedule, so `flags_remat` re-emits
// the compare after the call and `BLITZ_VERIFY` checks it. Found by
// `BLITZ_VERIFY` on the C-surface probes, whose output had matched by chance.

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    printf("%d\n", argc == 1);
    if (argc == 1) {
        printf("eq\n");
    } else {
        printf("ne\n");
    }
    double z = argc - 1;
    printf("%d\n", z < 0.5);
    if (z < 0.5) {
        printf("lt\n");
    } else {
        printf("ge\n");
    }
    return 0;
}

// OUTPUT: 1
// OUTPUT: eq
// OUTPUT: 1
// OUTPUT: lt
// EXIT: 0
