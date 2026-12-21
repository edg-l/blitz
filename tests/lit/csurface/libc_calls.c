// Calls into libc: string, memory and conversion functions.
//
// Part of the C-surface probe set: each file exercises one area of the
// language tinyc accepts, and its expected output is the reference
// compiler's, so run_diff.sh checks it against cc at both levels.

extern int printf(char* fmt, ...);
extern long strlen(char* s);
extern void* memcpy(void* d, void* s, long n);
extern void* memset(void* d, int c, long n);
extern int strcmp(char* a, char* b);
extern int abs(int x);
extern int atoi(char* s);
int main(int argc, char** argv) {
    char buf[32];
    memset(buf, 'x', 5);
    buf[5] = 0;
    printf("%s %ld\n", buf, strlen(buf));
    char src[6];
    src[0] = 'h'; src[1] = 'e'; src[2] = 'l'; src[3] = 'l'; src[4] = 'o'; src[5] = 0;
    memcpy(buf, src, 6);
    printf("%s %d %d\n", buf, strcmp(buf, "hello"), strcmp("a", "b") < 0);
    printf("%d %d\n", abs(-42), atoi("1234"));
    int nums[4];
    memset(nums, 0, 16);
    nums[2] = 7;
    printf("%d %d\n", nums[0], nums[2]);
    printf("%ld\n", strlen(argv[0]) > 0);
    return 0;
}

// OUTPUT: xxxxx 5
// OUTPUT: hello 0 1
// OUTPUT: 42 1234
// OUTPUT: 0 7
// OUTPUT: 1
// EXIT: 0
