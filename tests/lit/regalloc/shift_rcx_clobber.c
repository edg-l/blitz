// A variable shift clobbers RCX, and the allocator has to know it.
//
// The count is read from CL. When the count VReg is not in RCX -- here `sh`
// lives past the printf call, so a caller-saved RCX cannot hold it -- lowering
// moves it there, and that move overwrites whatever RCX held. Nothing told the
// allocator, so it gave RCX to the shift's own result: `mov rcx, rbx; shl ecx,
// cl` shifted the count by itself and printed 24 where C has 2400. A variable
// shift now carries an RCX clobber phantom like a division's RAX and RDX
// (`interference::instruction_clobbers`), and its result interferes with it.
// Found by probing the C surface against cc.

extern int printf(char* fmt, ...);

int main(int argc, char** argv) {
    int sh = argc + 2;
    short ss = -300;
    unsigned short us = 300;
    printf("%d %d\n", ss >> sh, us << sh);
    long one = 1;
    printf("%ld\n", one << (sh * 10));
    unsigned char c = 0x81;
    char sc = -127;
    printf("%d %d %d\n", c << sh, sc >> sh, c >> 1);
    printf("%d\n", sh);
    return 0;
}

// OUTPUT: -38 2400
// OUTPUT: 1073741824
// OUTPUT: 1032 -16 64
// OUTPUT: 3
// EXIT: 0
