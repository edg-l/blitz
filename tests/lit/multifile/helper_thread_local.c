// Helper file for multi_file_thread_local.c -- not a standalone test.
_Thread_local int own = 41;
_Thread_local long table[4];

int bump(void) {
    table[3] = table[3] + 1;
    own = own + 1;
    return own;
}
