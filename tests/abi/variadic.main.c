// OUTPUT: 0 0 0
// A double in one of the four argument registers is passed in the integer register of
// its position too, where the callee looks for it.
extern int printf(char* fmt, ...);
extern __attribute__((ms_abi)) int callee(int count, ...);

int main() {
    int none = callee(0);
    int in_registers = callee(3, 0.5, 1, 2.5);
    int on_stack = callee(7, 0.5, 1, 2.5, 3, 4.5, 5, 6.5);
    printf("%d %d %d\n", none, in_registers, on_stack);
    return 0;
}
